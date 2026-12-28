//! A Vulkan compute context for the device tests, through hand-written
//! bindings for only the compute subset they call ([`types`],
//! [`functions`]) and a driver loaded directly through its manifest
//! ([`icd`]). It runs kernels of the coverage kernels' interface: one
//! descriptor set of the input and scratch storage buffers and
//! [`PUSH_BYTES`] of push constants.
//!
//! It bounds what a test can do to the GPU and to the desktop that shares
//! it:
//!
//! - On a DRM render node ([`Gpu::open`]), it loads the driver directly
//!   without the Khronos loader or any layer, opens only the device whose
//!   render node the caller names, and submits only to a compute-only queue
//!   family, never to the graphics queue a compositor renders on. Its
//!   queue's `LOW` global priority only orders its jobs after others still
//!   waiting to reach the hardware.
//! - On software Vulkan ([`Gpu::open_cpu`]), it loads only Mesa lavapipe
//!   manifests (`lvp_icd*.json`) and accepts only a
//!   `VK_PHYSICAL_DEVICE_TYPE_CPU` device, never falling back to a hardware
//!   GPU. Only in CPU mode with validation requested does it load
//!   `libvulkan.so.1` (with `VK_DRIVER_FILES` restricted to those software
//!   manifests and implicit layers disabled) and enable
//!   `VK_LAYER_KHRONOS_validation`.
//! - It enables `robustBufferAccess`, so a storage-buffer access out of
//!   bounds touches no memory but the bound buffer's.
//! - It binds the input and scratch buffers for each submission, borrowed
//!   until it has finished, and checks every fill and copy against its
//!   buffers' sizes, which robustness does not cover.
//! - It aborts the process when a submission fails, the device is lost, or
//!   a submission has not finished its fence timeout after it started
//!   ([`FENCE_TIMEOUT`] on hardware, well before amdgpu's 2 s job timeout;
//!   [`CPU_FENCE_TIMEOUT`] on software Vulkan), and a [`Watchdog`] aborts
//!   it when any call into the driver outlives its limit, so a hung
//!   submission never leaves the process waiting or submitting more.

mod functions;
mod icd;
mod tests;
mod types;
mod watchdog;

use std::ffi::{CStr, c_char, c_void};
use std::io::Write;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use functions::{DestroyDebugUtilsMessengerEXT, DeviceFunctions, Entry, InstanceFunctions};
use types::*;
pub use types::{
    ACCESS_2_HOST_READ, ACCESS_2_SHADER_STORAGE_READ, ACCESS_2_SHADER_STORAGE_WRITE,
    ACCESS_2_TRANSFER_READ, ACCESS_2_TRANSFER_WRITE, BUFFER_USAGE_STORAGE_BUFFER,
    BUFFER_USAGE_TRANSFER_DST, BUFFER_USAGE_TRANSFER_SRC, MEMORY_PROPERTY_DEVICE_LOCAL,
    MEMORY_PROPERTY_HOST_CACHED, MEMORY_PROPERTY_HOST_COHERENT, MEMORY_PROPERTY_HOST_VISIBLE,
    PIPELINE_STAGE_2_ALL_TRANSFER, PIPELINE_STAGE_2_COMPUTE_SHADER, PIPELINE_STAGE_2_HOST,
};
use watchdog::Watchdog;

use super::super::{INPUT_BINDING, PUSH_BYTES, SCRATCH_BINDING};

/// How long after a submission starts it must have finished, or the
/// process aborts: the largest the tests make takes milliseconds, and
/// amdgpu resets a job 2 s after it is queued on its ring at the earliest.
/// So a fence that signals within this time is never one of a job the
/// kernel reset, whose fence also signals, and whose wait also succeeds.
pub const FENCE_TIMEOUT: Duration = Duration::from_millis(500);

/// How long a software Vulkan (`lavapipe`) submission may take before the
/// process aborts: the corpus's largest batch executes on the CPU.
pub const CPU_FENCE_TIMEOUT: Duration = Duration::from_secs(60);

/// How much longer than the fence timeout the watchdog lets the wait
/// itself take.
const WAIT_MARGIN: Duration = Duration::from_millis(500);

/// How long any other call into the driver, or the whole of opening or
/// closing a device, may take before the watchdog aborts the process.
pub const CALL_LIMIT: Duration = Duration::from_secs(10);

/// The extension that sets a queue's global priority.
const GLOBAL_PRIORITY: &CStr = c"VK_KHR_global_priority";

/// The extension that gives a device's DRM nodes.
const PHYSICAL_DEVICE_DRM: &CStr = c"VK_EXT_physical_device_drm";

/// The Khronos validation layer, enabled only in validated CPU mode.
const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// The debug-utils instance extension, enabled only in validated CPU mode.
const DEBUG_UTILS: &CStr = c"VK_EXT_debug_utils";

/// Loader variables that can add hardware ICDs, filter drivers, or
/// re-enable implicit layers even when `VK_DRIVER_FILES` and
/// `VK_LOADER_LAYERS_DISABLE` are set.
const CONFLICTING_LOADER_VARS: [&str; 7] = [
    "VK_ADD_DRIVER_FILES",
    "VK_ICD_FILENAMES",
    "VK_LOADER_DRIVERS_DISABLE",
    "VK_LOADER_DRIVERS_SELECT",
    "VK_LOADER_LAYERS_ALLOW",
    "VK_LOADER_LAYERS_ENABLE",
    "VK_INSTANCE_LAYERS",
];

/// Parses the `Threads:` field of Linux `/proc/self/status`. O(n) for n
/// bytes.
fn parse_thread_count(status: &str) -> Option<usize> {
    status
        .lines()
        .find_map(|line| line.strip_prefix("Threads:"))?
        .trim()
        .parse()
        .ok()
}

/// Restricts the Khronos Vulkan loader environment to `manifests` with
/// implicit layers disabled, at most once per process, before
/// `libvulkan.so.1` or a watchdog thread starts.
fn configure_loader_env(manifests: &[PathBuf]) -> Result<(), String> {
    static LOADER_ENV: OnceLock<Result<(), String>> = OnceLock::new();
    LOADER_ENV
        .get_or_init(|| {
            let driver_files = std::env::join_paths(manifests)
                .map_err(|error| format!("joining CPU ICD paths: {error}"))?;
            let already_locked_down = std::env::var_os("VK_DRIVER_FILES").as_deref()
                == Some(driver_files.as_os_str())
                && std::env::var_os("VK_LOADER_LAYERS_DISABLE").as_deref()
                    == Some(std::ffi::OsStr::new("~implicit~"))
                && std::env::var_os("NODEVICE_SELECT").as_deref()
                    == Some(std::ffi::OsStr::new("1"))
                && CONFLICTING_LOADER_VARS
                    .iter()
                    .all(|name| std::env::var_os(name).is_none());
            if already_locked_down {
                return Ok(());
            }
            let status = std::fs::read_to_string("/proc/self/status").map_err(|error| {
                format!("reading /proc/self/status before configuring libvulkan.so.1: {error}")
            })?;
            let threads =
                parse_thread_count(&status).ok_or("missing Threads count in /proc/self/status")?;
            if threads > 2 {
                return Err(format!(
                    "FAETYPE_TEST_GPU_VALIDATE=1 requires --test-threads=1 so the Vulkan \
                     loader environment can be configured without concurrent test threads \
                     (found {threads} threads)"
                ));
            }
            // SAFETY: runs at most once before `open_cpu` spawns its
            // watchdog thread and while at most two threads exist (the
            // test harness's main thread waiting on this test, and this
            // test thread itself), so no other thread reads the process
            // environment concurrently.
            unsafe {
                std::env::set_var("VK_DRIVER_FILES", &driver_files);
                std::env::set_var("VK_LOADER_LAYERS_DISABLE", "~implicit~");
                std::env::set_var("NODEVICE_SELECT", "1");
                for name in CONFLICTING_LOADER_VARS {
                    std::env::remove_var(name);
                }
            }
            Ok(())
        })
        .clone()
}

struct ValidationState {
    errors: Mutex<Vec<String>>,
}

const _: () = {
    const fn assert_sync<T: Sync>() {}
    assert_sync::<ValidationState>();
};

/// A `VK_EXT_debug_utils` messenger and the error list its callback fills.
struct Validation {
    messenger: DebugUtilsMessengerEXT,
    destroy_messenger: Option<DestroyDebugUtilsMessengerEXT>,
    /// Owned raw pointer created with `Box::into_raw` so its address stays
    /// fixed when `Validation` moves; reclaimed in `Drop` after the
    /// messenger and instance have been destroyed.
    state: *mut ValidationState,
}

impl Validation {
    fn new() -> Validation {
        Validation {
            messenger: DebugUtilsMessengerEXT::NULL,
            destroy_messenger: None,
            state: Box::into_raw(Box::new(ValidationState {
                errors: Mutex::new(Vec::new()),
            })),
        }
    }

    fn create_info(&self) -> DebugUtilsMessengerCreateInfoEXT {
        DebugUtilsMessengerCreateInfoEXT {
            message_severity: DEBUG_UTILS_MESSAGE_SEVERITY_WARNING
                | DEBUG_UTILS_MESSAGE_SEVERITY_ERROR,
            message_type: DEBUG_UTILS_MESSAGE_TYPE_GENERAL | DEBUG_UTILS_MESSAGE_TYPE_VALIDATION,
            pfn_user_callback: Some(validation_callback),
            p_user_data: self.state.cast(),
            ..Default::default()
        }
    }

    fn attach(&mut self, entry: &Entry, instance: Instance) -> Result<(), String> {
        // SAFETY: `instance` was created with `VK_EXT_debug_utils` enabled
        // through `entry`.
        let (create, destroy) = unsafe { InstanceFunctions::load_debug_utils(entry, instance) }
            .map_err(|missing| missing.to_string())?;
        let info = self.create_info();
        let mut messenger = DebugUtilsMessengerEXT::NULL;
        // SAFETY: `info` and `self.state` outlive the call; `self.state`
        // stays valid until after `destroy_messenger` and
        // `destroy_instance` run.
        check("vkCreateDebugUtilsMessengerEXT", unsafe {
            create(instance, &info, std::ptr::null(), &mut messenger)
        })?;
        self.messenger = messenger;
        self.destroy_messenger = Some(destroy);
        Ok(())
    }

    /// Destroys the debug messenger if one was created.
    ///
    /// # Safety
    ///
    /// `instance` must be the instance the messenger was created on, and
    /// the messenger must not be destroyed twice.
    unsafe fn destroy_messenger(&mut self, instance: Instance) {
        if let Some(destroy) = self.destroy_messenger.take() {
            // SAFETY: caller guarantees `instance` matches and the handle
            // is destroyed once.
            unsafe { destroy(instance, self.messenger, std::ptr::null()) };
            self.messenger = DebugUtilsMessengerEXT::NULL;
        }
    }

    fn take_errors(&self) -> Vec<String> {
        // SAFETY: `self.state` came from `Box::into_raw` and is reclaimed
        // only in `Drop`.
        let state = unsafe { &*self.state };
        let mut errors = state.errors.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::take(&mut *errors)
    }
}

impl Drop for Validation {
    fn drop(&mut self) {
        debug_assert!(self.destroy_messenger.is_none());
        // SAFETY: `self.state` came from `Box::into_raw`, and both the
        // messenger and instance have been destroyed before `Validation`
        // drops.
        unsafe { drop(Box::from_raw(self.state)) };
    }
}

/// Prints every validation warning and error to stderr, and records errors
/// so the test fails.
unsafe extern "system" fn validation_callback(
    severity: Flags,
    _message_types: Flags,
    data: *const DebugUtilsMessengerCallbackDataEXT,
    user_data: *mut c_void,
) -> Bool32 {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let is_error = severity & DEBUG_UTILS_MESSAGE_SEVERITY_ERROR != 0;
        let level = if is_error { "error" } else { "warning" };
        let message = if data.is_null() {
            "<null callback data>".to_string()
        } else {
            // SAFETY: Vulkan passes a valid callback data structure for the
            // duration of the call.
            let data = unsafe { &*data };
            if data.p_message.is_null() {
                "<null message>".to_string()
            } else {
                // SAFETY: `p_message` is a NUL-terminated string for the
                // duration of the call.
                unsafe { CStr::from_ptr(data.p_message) }
                    .to_string_lossy()
                    .into_owned()
            }
        };
        let _ = writeln!(std::io::stderr(), "vulkan validation {level}: {message}");
        if is_error && !user_data.is_null() {
            // SAFETY: `user_data` is the `ValidationState` pointer created by
            // `Box::into_raw` and kept alive past `vkDestroyInstance`;
            // `ValidationState` is `Sync`, so concurrent callbacks are sound.
            let state = unsafe { &*user_data.cast::<ValidationState>() };
            state
                .errors
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(message);
        }
    }));
    FALSE
}

/// Destroys `validation`'s messenger (if any) and then `instance`, before
/// `validation` drops and reclaims its callback state.
///
/// # Safety
///
/// `instance` must have no child objects left other than `validation`'s
/// messenger.
unsafe fn destroy_instance_and_validation(
    functions: &InstanceFunctions,
    instance: Instance,
    validation: Option<Validation>,
) {
    if let Some(mut validation) = validation {
        // SAFETY: caller guarantees `instance` has no remaining child
        // objects other than this messenger.
        unsafe { validation.destroy_messenger(instance) };
        // SAFETY: the messenger has just been destroyed.
        unsafe { (functions.destroy_instance)(instance, std::ptr::null()) };
        drop(validation);
    } else {
        // SAFETY: the instance has no child objects left.
        unsafe { (functions.destroy_instance)(instance, std::ptr::null()) };
    }
}

/// A device, its compute queue, and the coverage kernels' layout. Every
/// handle that is not null is destroyed when it drops.
pub struct Gpu {
    watchdog: Watchdog,
    instance: Instance,
    instance_functions: InstanceFunctions,
    validation: Option<Validation>,
    fence_timeout: Duration,
    device: Device,
    functions: DeviceFunctions,
    queue: Queue,
    memory: PhysicalDeviceMemoryProperties,
    set_layout: DescriptorSetLayout,
    layout: PipelineLayout,
    descriptor_pool: DescriptorPool,
    set: DescriptorSet,
    command_pool: CommandPool,
    commands: CommandBuffer,
    fence: Fence,
    /// The device's name and its driver's manifest, for messages.
    pub name: String,
}

/// Fails with the call's name and its `VkResult` unless it is
/// `VK_SUCCESS`: the tests expect no other success code.
fn check(what: &str, result: ResultCode) -> Result<(), String> {
    if result == SUCCESS {
        Ok(())
    } else {
        Err(format!("{what} returned VkResult {result}"))
    }
}

/// The NUL-terminated name in `bytes` as text. O(n) for n bytes.
fn name_of(bytes: &[c_char]) -> String {
    let bytes: Vec<u8> = bytes
        .iter()
        .map(|&byte| u8::from_ne_bytes(byte.to_ne_bytes()))
        .take_while(|&byte| byte != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The DRM major and minor numbers of the character device at `node`,
/// decoded as glibc's `gnu_dev_major` and `gnu_dev_minor` do. O(1).
fn device_numbers(node: &Path) -> Result<(i64, i64), String> {
    let metadata =
        std::fs::metadata(node).map_err(|error| format!("{}: {error}", node.display()))?;
    if !metadata.file_type().is_char_device() {
        return Err(format!("{} is not a character device", node.display()));
    }
    let rdev = metadata.rdev();
    let major = ((rdev >> 8) & 0xfff) | ((rdev >> 32) & 0xffff_f000);
    let minor = (rdev & 0xff) | ((rdev >> 12) & 0xffff_ff00);
    Ok((major as i64, minor as i64))
}

/// An instance of one driver and its physical device.
struct Found {
    instance: Instance,
    functions: InstanceFunctions,
    validation: Option<Validation>,
    physical: PhysicalDevice,
    properties: PhysicalDeviceProperties,
    manifest: PathBuf,
}

impl Gpu {
    /// Opens the device whose render node is `node`, through the first
    /// driver manifest whose instance enumerates it, with one queue of a
    /// compute-only family at `LOW` global priority, `robustBufferAccess`,
    /// and `synchronization2`. Fails when no driver serves the node, or
    /// the device is below Vulkan 1.3 or lacks any of those.
    pub fn open(node: &Path) -> Result<Gpu, String> {
        let (major, minor) = device_numbers(node)?;
        let watchdog = Watchdog::start();
        watchdog.guard("opening the device", CALL_LIMIT, || {
            let mut reasons = Vec::new();
            for manifest in icd::manifests() {
                match find(&manifest, major, minor) {
                    Ok(Some(found)) => {
                        return Gpu::create(found, watchdog.clone(), false, FENCE_TIMEOUT);
                    }
                    Ok(None) => reasons.push(format!("{}: not the node's", manifest.display())),
                    Err(error) => reasons.push(format!("{}: {error}", manifest.display())),
                }
            }
            Err(format!(
                "no driver serves {}: {}",
                node.display(),
                reasons.join("; ")
            ))
        })
    }

    /// Opens a software Vulkan (`VK_PHYSICAL_DEVICE_TYPE_CPU`, e.g. Mesa
    /// `lavapipe`) device without touching any hardware GPU or DRM render
    /// node. Requires `robustBufferAccess`, `synchronization2`, and any
    /// queue family with `VK_QUEUE_COMPUTE_BIT`, and uses
    /// [`CPU_FENCE_TIMEOUT`]. When `validate` is true, restricts
    /// `VK_DRIVER_FILES` to `lvp_icd*.json`, disables implicit layers and
    /// conflicting loader overrides (requiring `--test-threads=1` when the
    /// process environment is not already locked down), loads
    /// `libvulkan.so.1`, and enables `VK_LAYER_KHRONOS_validation`.
    pub fn open_cpu(validate: bool) -> Result<Gpu, String> {
        let manifests = icd::cpu_manifests();
        if manifests.is_empty() {
            return Err(
                "no CPU Vulkan ICD (lvp_icd*.json) found in /etc/vulkan/icd.d, \
                 /usr/local/share/vulkan/icd.d, or /usr/share/vulkan/icd.d; \
                 install vulkan-swrast to run with FAETYPE_TEST_GPU=cpu"
                    .into(),
            );
        }
        if validate {
            configure_loader_env(&manifests)?;
        }
        let watchdog = Watchdog::start();
        watchdog.guard("opening the device", CALL_LIMIT, || {
            if validate {
                let driver = icd::load_loader()?;
                match find_cpu(driver, true)? {
                    Some(found) => Gpu::create(found, watchdog.clone(), true, CPU_FENCE_TIMEOUT),
                    None => Err(
                        "no VK_PHYSICAL_DEVICE_TYPE_CPU device enumerated through libvulkan.so.1 \
                         with lvp_icd*.json; install vulkan-swrast to run with FAETYPE_TEST_GPU=cpu"
                            .into(),
                    ),
                }
            } else {
                let mut reasons = Vec::new();
                for manifest in manifests {
                    let driver = match icd::load(&manifest) {
                        Ok(driver) => driver,
                        Err(error) => {
                            reasons.push(format!("{}: {error}", manifest.display()));
                            continue;
                        }
                    };
                    match find_cpu(driver, false) {
                        Ok(Some(found)) => {
                            return Gpu::create(found, watchdog.clone(), true, CPU_FENCE_TIMEOUT);
                        }
                        Ok(None) => reasons.push(format!(
                            "{}: no VK_PHYSICAL_DEVICE_TYPE_CPU device",
                            manifest.display()
                        )),
                        Err(error) => reasons.push(format!("{}: {error}", manifest.display())),
                    }
                }
                Err(format!(
                    "no CPU Vulkan device found via lvp_icd*.json (install vulkan-swrast): {}",
                    reasons.join("; ")
                ))
            }
        })
    }

    /// Creates the device on `found`'s physical device and the objects
    /// every submission shares, taking `found`'s instance either way.
    fn create(
        found: Found,
        watchdog: Watchdog,
        cpu: bool,
        fence_timeout: Duration,
    ) -> Result<Gpu, String> {
        let Found {
            instance,
            functions: instance_functions,
            validation,
            physical,
            properties,
            manifest,
        } = found;
        let version = properties.driver_version;
        let validated = if validation.is_some() {
            ", validated"
        } else {
            ""
        };
        let name = format!(
            "{}, driver version {}.{}.{}, through {}{validated}",
            name_of(&properties.device_name),
            version >> 22,
            (version >> 12) & 0x3ff,
            version & 0xfff,
            manifest.display()
        );
        let device = match device(&instance_functions, physical, &properties, cpu) {
            Ok(device) => device,
            Err(error) => {
                // SAFETY: the instance has no child objects left other
                // than `validation`'s messenger.
                unsafe {
                    destroy_instance_and_validation(&instance_functions, instance, validation)
                };
                return Err(format!("{name}: {error}"));
            }
        };
        // SAFETY: the device was created with Vulkan 1.3 from this
        // instance.
        let functions = match unsafe { DeviceFunctions::load(&instance_functions, device.0) } {
            Ok(functions) => functions,
            // The device (and instance/validation state) leaks: without the
            // driver's vkDestroyDevice it cannot be destroyed, and the
            // process ends with the test.
            Err(missing) => {
                std::mem::forget(validation);
                return Err(format!("{name}: {missing}"));
            }
        };
        let mut memory = PhysicalDeviceMemoryProperties::default();
        // SAFETY: a valid out pointer.
        unsafe {
            (instance_functions.get_physical_device_memory_properties)(physical, &mut memory)
        };
        let mut queue = Queue::NULL;
        // SAFETY: the device has one queue of the family.
        unsafe { (functions.get_device_queue)(device.0, device.1, 0, &mut queue) };
        let mut gpu = Gpu {
            watchdog,
            instance,
            instance_functions,
            validation,
            fence_timeout,
            device: device.0,
            functions,
            queue,
            memory,
            set_layout: DescriptorSetLayout::NULL,
            layout: PipelineLayout::NULL,
            descriptor_pool: DescriptorPool::NULL,
            set: DescriptorSet::NULL,
            command_pool: CommandPool::NULL,
            commands: CommandBuffer::NULL,
            fence: Fence::NULL,
            name,
        };
        // On failure the partly made context drops, destroying what it
        // holds.
        if let Err(error) = gpu.shared_objects(device.1) {
            let validation_errors = gpu
                .validation
                .as_ref()
                .map(Validation::take_errors)
                .unwrap_or_default();
            return if validation_errors.is_empty() {
                Err(format!("{}: {error}", gpu.name))
            } else {
                Err(format!(
                    "{}: {error}; Vulkan validation error(s):\n{}",
                    gpu.name,
                    validation_errors.join("\n")
                ))
            };
        }
        gpu.check_validation()?;
        Ok(gpu)
    }

    /// Fails when the validation layer has recorded any error since the
    /// last check.
    fn check_validation(&self) -> Result<(), String> {
        let Some(validation) = &self.validation else {
            return Ok(());
        };
        let errors = validation.take_errors();
        if errors.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "{}: Vulkan validation error(s):\n{}",
                self.name,
                errors.join("\n")
            ))
        }
    }

    /// Creates the descriptor set layout, pipeline layout, descriptor set,
    /// command buffer, and fence every submission shares, on `family`.
    fn shared_objects(&mut self, family: u32) -> Result<(), String> {
        let (device, f) = (self.device, &self.functions);
        const { assert!(INPUT_BINDING.set == 0 && SCRATCH_BINDING.set == 0) };
        let bindings = [INPUT_BINDING.binding, SCRATCH_BINDING.binding].map(|binding| {
            DescriptorSetLayoutBinding {
                binding,
                descriptor_type: DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: SHADER_STAGE_COMPUTE,
                immutable_samplers: std::ptr::null(),
            }
        });
        let info = DescriptorSetLayoutCreateInfo {
            binding_count: bindings.len() as u32,
            bindings: bindings.as_ptr(),
            ..Default::default()
        };
        // SAFETY: `info` and its bindings outlive the call.
        check("vkCreateDescriptorSetLayout", unsafe {
            (f.create_descriptor_set_layout)(device, &info, std::ptr::null(), &mut self.set_layout)
        })?;
        let push = PushConstantRange {
            stage_flags: SHADER_STAGE_COMPUTE,
            offset: 0,
            size: PUSH_BYTES,
        };
        let info = PipelineLayoutCreateInfo {
            set_layout_count: 1,
            set_layouts: &self.set_layout,
            push_constant_range_count: 1,
            push_constant_ranges: &push,
            ..Default::default()
        };
        // SAFETY: as above.
        check("vkCreatePipelineLayout", unsafe {
            (f.create_pipeline_layout)(device, &info, std::ptr::null(), &mut self.layout)
        })?;
        let size = DescriptorPoolSize {
            descriptor_type: DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: bindings.len() as u32,
        };
        let info = DescriptorPoolCreateInfo {
            max_sets: 1,
            pool_size_count: 1,
            pool_sizes: &size,
            ..Default::default()
        };
        // SAFETY: as above.
        check("vkCreateDescriptorPool", unsafe {
            (f.create_descriptor_pool)(device, &info, std::ptr::null(), &mut self.descriptor_pool)
        })?;
        let info = DescriptorSetAllocateInfo {
            descriptor_pool: self.descriptor_pool,
            descriptor_set_count: 1,
            set_layouts: &self.set_layout,
            ..Default::default()
        };
        // SAFETY: the pool has room for the one set.
        check("vkAllocateDescriptorSets", unsafe {
            (f.allocate_descriptor_sets)(device, &info, &mut self.set)
        })?;
        let info = CommandPoolCreateInfo {
            queue_family_index: family,
            ..Default::default()
        };
        // SAFETY: as above.
        check("vkCreateCommandPool", unsafe {
            (f.create_command_pool)(device, &info, std::ptr::null(), &mut self.command_pool)
        })?;
        let info = CommandBufferAllocateInfo {
            command_pool: self.command_pool,
            level: COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        };
        // SAFETY: as above.
        check("vkAllocateCommandBuffers", unsafe {
            (f.allocate_command_buffers)(device, &info, &mut self.commands)
        })?;
        let info = FenceCreateInfo::default();
        // SAFETY: as above.
        check("vkCreateFence", unsafe {
            (f.create_fence)(device, &info, std::ptr::null(), &mut self.fence)
        })
    }

    /// A compute pipeline of the SPIR-V module `words`, whose entry point
    /// is `main`.
    pub fn pipeline(&self, words: &[u32]) -> Result<ComputePipeline<'_>, String> {
        let pipeline: Result<_, String> =
            self.watchdog.guard("creating a pipeline", CALL_LIMIT, || {
                let (device, f) = (self.device, &self.functions);
                let info = ShaderModuleCreateInfo {
                    code_size: 4 * words.len(),
                    code: words.as_ptr(),
                    ..Default::default()
                };
                let mut module = ShaderModule::NULL;
                // SAFETY: the words outlive the call.
                check("vkCreateShaderModule", unsafe {
                    (f.create_shader_module)(device, &info, std::ptr::null(), &mut module)
                })?;
                let info = ComputePipelineCreateInfo {
                    stage: PipelineShaderStageCreateInfo {
                        stage: SHADER_STAGE_COMPUTE,
                        module,
                        name: c"main".as_ptr(),
                        ..Default::default()
                    },
                    layout: self.layout,
                    base_pipeline_index: -1,
                    ..Default::default()
                };
                let mut pipeline = Pipeline::NULL;
                // SAFETY: as above; the module may go once the pipeline exists.
                let result = unsafe {
                    (f.create_compute_pipelines)(
                        device,
                        PipelineCache::NULL,
                        1,
                        &info,
                        std::ptr::null(),
                        &mut pipeline,
                    )
                };
                // SAFETY: no pipeline creation uses the module any more.
                unsafe { (f.destroy_shader_module)(device, module, std::ptr::null()) };
                check("vkCreateComputePipelines", result)?;
                Ok(ComputePipeline {
                    gpu: self,
                    handle: pipeline,
                })
            });
        let pipeline = pipeline?;
        self.check_validation()?;
        Ok(pipeline)
    }

    /// A buffer of `bytes` for `usage` in memory of a type with every
    /// flag of `wanted`, preferring one that also has `preferred`, mapped
    /// when host-visible, which it must be only together with
    /// host-coherent. `bytes` is above 0. O(m) for m memory types, besides
    /// the driver's work.
    pub fn buffer(
        &self,
        bytes: u64,
        usage: Flags,
        wanted: Flags,
        preferred: Flags,
    ) -> Result<GpuBuffer<'_>, String> {
        let buffer: Result<_, String> =
            self.watchdog.guard("creating a buffer", CALL_LIMIT, || {
                let (device, f) = (self.device, &self.functions);
                let info = BufferCreateInfo {
                    size: bytes,
                    usage,
                    sharing_mode: SHARING_MODE_EXCLUSIVE,
                    ..Default::default()
                };
                let mut buffer = GpuBuffer {
                    gpu: self,
                    buffer: Buffer::NULL,
                    memory: DeviceMemory::NULL,
                    mapped: std::ptr::null_mut(),
                    bytes,
                };
                // SAFETY: `info` outlives the call.
                check("vkCreateBuffer", unsafe {
                    (f.create_buffer)(device, &info, std::ptr::null(), &mut buffer.buffer)
                })?;
                let mut requirements = MemoryRequirements::default();
                // SAFETY: the buffer is this device's.
                unsafe {
                    (f.get_buffer_memory_requirements)(device, buffer.buffer, &mut requirements)
                };
                let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
                let fits = |index: usize, flags: Flags| {
                    requirements.memory_type_bits & (1 << index) != 0
                        && types[index].property_flags & flags == flags
                };
                let index = (0..types.len())
                    .find(|&index| fits(index, wanted | preferred))
                    .or_else(|| (0..types.len()).find(|&index| fits(index, wanted)))
                    .ok_or_else(|| format!("no memory type has the flags {wanted:#x}"))?;
                let info = MemoryAllocateInfo {
                    allocation_size: requirements.size,
                    memory_type_index: index as u32,
                    ..Default::default()
                };
                // SAFETY: as above.
                check("vkAllocateMemory", unsafe {
                    (f.allocate_memory)(device, &info, std::ptr::null(), &mut buffer.memory)
                })?;
                // SAFETY: the memory is of a type the buffer takes, unbound,
                // and as large as the buffer requires.
                check("vkBindBufferMemory", unsafe {
                    (f.bind_buffer_memory)(device, buffer.buffer, buffer.memory, 0)
                })?;
                if wanted & MEMORY_PROPERTY_HOST_VISIBLE != 0 {
                    assert!(
                        wanted & MEMORY_PROPERTY_HOST_COHERENT != 0,
                        "a host-visible buffer is host-coherent"
                    );
                    let mut mapped = std::ptr::null_mut();
                    // SAFETY: host-visible memory, mapped once, whole.
                    check("vkMapMemory", unsafe {
                        (f.map_memory)(device, buffer.memory, 0, !0, 0, &mut mapped)
                    })?;
                    buffer.mapped = mapped.cast();
                }
                Ok(buffer)
            });
        let buffer = buffer?;
        self.check_validation()?;
        Ok(buffer)
    }

    /// Points the descriptor set at the whole of `input` and `scratch`,
    /// records the commands `record` gives into the command buffer with
    /// the set bound, submits them, and waits for them, so both buffers
    /// stay borrowed until the device has finished with them; aborts the
    /// process when the submission fails, the device is lost, or the
    /// submission has not finished its fence timeout after it started.
    pub fn submit(
        &self,
        input: &GpuBuffer,
        scratch: &GpuBuffer,
        record: impl FnOnce(&mut Commands),
    ) -> Result<(), String> {
        let (device, f) = (self.device, &self.functions);
        let infos = [input, scratch].map(|buffer| DescriptorBufferInfo {
            buffer: buffer.buffer,
            offset: 0,
            range: buffer.bytes,
        });
        let writes = [INPUT_BINDING.binding, SCRATCH_BINDING.binding]
            .iter()
            .zip(&infos)
            .map(|(&binding, info)| WriteDescriptorSet {
                dst_set: self.set,
                dst_binding: binding,
                descriptor_count: 1,
                descriptor_type: DESCRIPTOR_TYPE_STORAGE_BUFFER,
                buffer_info: info,
                ..Default::default()
            })
            .collect::<Vec<_>>();
        self.watchdog.guard("recording", CALL_LIMIT, || {
            // SAFETY: the writes and their buffer infos outlive the call,
            // and no submission is pending, so none uses the set.
            unsafe {
                (f.update_descriptor_sets)(
                    device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    std::ptr::null(),
                )
            };
            // SAFETY: the pool's command buffer is not pending: every
            // submission is waited for.
            check("vkResetCommandPool", unsafe {
                (f.reset_command_pool)(device, self.command_pool, 0)
            })?;
            let begin = CommandBufferBeginInfo {
                flags: COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT,
                ..Default::default()
            };
            // SAFETY: the buffer was just reset.
            check("vkBeginCommandBuffer", unsafe {
                (f.begin_command_buffer)(self.commands, &begin)
            })?;
            // SAFETY: the set is compatible with the layout every pipeline
            // of this context has.
            unsafe {
                (f.cmd_bind_descriptor_sets)(
                    self.commands,
                    PIPELINE_BIND_POINT_COMPUTE,
                    self.layout,
                    0,
                    1,
                    &self.set,
                    0,
                    std::ptr::null(),
                )
            };
            record(&mut Commands { gpu: self });
            // SAFETY: the buffer is recording.
            check("vkEndCommandBuffer", unsafe {
                (f.end_command_buffer)(self.commands)
            })
        })?;
        let buffer = CommandBufferSubmitInfo {
            command_buffer: self.commands,
            ..Default::default()
        };
        let info = SubmitInfo2 {
            command_buffer_info_count: 1,
            command_buffer_infos: &buffer,
            ..Default::default()
        };
        let fence_timeout = self.fence_timeout;
        let deadline = Instant::now() + fence_timeout;
        let submitted = self.watchdog.guard("vkQueueSubmit2", CALL_LIMIT, || {
            // SAFETY: the buffer is executable, the fence unsignalled, and
            // the queue used by this thread alone.
            unsafe { (f.queue_submit2)(self.queue, 1, &info, self.fence) }
        });
        if submitted != SUCCESS {
            watchdog::abort(&format!(
                "{}: vkQueueSubmit2 returned VkResult {submitted}",
                self.name
            ));
        }
        let timeout = deadline
            .saturating_duration_since(Instant::now())
            .as_nanos() as u64;
        let waited = self
            .watchdog
            .guard("vkWaitForFences", fence_timeout + WAIT_MARGIN, || {
                // SAFETY: the fence is this device's.
                unsafe { (f.wait_for_fences)(device, 1, &self.fence, TRUE, timeout) }
            });
        match waited {
            SUCCESS if Instant::now() > deadline => {
                let note = if fence_timeout == FENCE_TIMEOUT {
                    ", so the kernel may have reset it"
                } else {
                    ""
                };
                watchdog::abort(&format!(
                    "{}: a submission finished, but later than {fence_timeout:?} after it \
                     started{note}",
                    self.name
                ))
            }
            SUCCESS => {}
            TIMEOUT => watchdog::abort(&format!(
                "{}: a submission did not finish within {fence_timeout:?}",
                self.name
            )),
            ERROR_DEVICE_LOST => watchdog::abort(&format!("{}: the device was lost", self.name)),
            code => watchdog::abort(&format!(
                "{}: vkWaitForFences returned VkResult {code}",
                self.name
            )),
        }
        self.watchdog.guard("vkResetFences", CALL_LIMIT, || {
            // SAFETY: the fence is signalled and no submission uses it.
            check("vkResetFences", unsafe {
                (f.reset_fences)(device, 1, &self.fence)
            })
        })?;
        self.check_validation()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.watchdog.guard("closing the device", CALL_LIMIT, || {
            let (device, f) = (self.device, &self.functions);
            // SAFETY: no submission is pending, as every one is waited
            // for, and each handle that is not null is this device's,
            // destroyed once, children before parents. Destroying a null
            // handle does nothing.
            unsafe {
                (f.destroy_fence)(device, self.fence, std::ptr::null());
                (f.destroy_command_pool)(device, self.command_pool, std::ptr::null());
                (f.destroy_descriptor_pool)(device, self.descriptor_pool, std::ptr::null());
                (f.destroy_pipeline_layout)(device, self.layout, std::ptr::null());
                (f.destroy_descriptor_set_layout)(device, self.set_layout, std::ptr::null());
                (f.destroy_device)(device, std::ptr::null());
                if let Some(validation) = &mut self.validation {
                    validation.destroy_messenger(self.instance);
                }
                (self.instance_functions.destroy_instance)(self.instance, std::ptr::null());
            }
        });
        if let Some(validation) = self.validation.take() {
            let errors = validation.take_errors();
            drop(validation);
            if !errors.is_empty() && !std::thread::panicking() {
                panic!(
                    "{}: Vulkan validation error(s) during cleanup:\n{}",
                    self.name,
                    errors.join("\n")
                );
            }
        }
    }
}

/// The physical device that the driver of `manifest` enumerates at the
/// render node `major`:`minor`, with its instance; `None`, the instance
/// destroyed, when it enumerates none there. O(d × e) for d devices of e
/// extensions, besides the driver's work.
fn find(manifest: &Path, major: i64, minor: i64) -> Result<Option<Found>, String> {
    let driver = icd::load(manifest)?;
    // SAFETY: the driver is negotiated and its library never unloaded.
    let entry = unsafe { Entry::load(driver.get_instance_proc_addr) }
        .map_err(|missing| missing.to_string())?;
    let application = ApplicationInfo {
        application_name: c"faetype device tests".as_ptr(),
        api_version: API_VERSION_1_3,
        ..Default::default()
    };
    let info = InstanceCreateInfo {
        application_info: &application,
        ..Default::default()
    };
    let mut instance = Instance::NULL;
    // SAFETY: `info` and what it points to outlive the call.
    check("vkCreateInstance", unsafe {
        (entry.create_instance)(&info, std::ptr::null(), &mut instance)
    })?;
    // SAFETY: the instance was created with API version 1.3. A driver
    // that lacks a command leaks the instance, as it lacks a way to
    // destroy it.
    let functions = unsafe { InstanceFunctions::load(&entry, instance) }
        .map_err(|missing| missing.to_string())?;
    let found = (|| {
        for physical in physical_devices(&functions, instance)? {
            if !has_extension(&functions, physical, PHYSICAL_DEVICE_DRM)? {
                continue;
            }
            let mut drm = PhysicalDeviceDrmPropertiesEXT::default();
            let mut properties = PhysicalDeviceProperties2 {
                p_next: (&raw mut drm).cast(),
                ..Default::default()
            };
            // SAFETY: the chain holds a structure of an extension the
            // device supports, and outlives the call.
            unsafe { (functions.get_physical_device_properties2)(physical, &mut properties) };
            if drm.has_render == TRUE && (drm.render_major, drm.render_minor) == (major, minor) {
                return Ok(Some((physical, properties.properties)));
            }
        }
        Ok(None)
    })();
    match found {
        Ok(Some((physical, properties))) => Ok(Some(Found {
            instance,
            functions,
            validation: None,
            physical,
            properties,
            manifest: driver.manifest,
        })),
        other => {
            // SAFETY: the instance has no child objects.
            unsafe { (functions.destroy_instance)(instance, std::ptr::null()) };
            other.map(|_| None)
        }
    }
}

/// The first `VK_PHYSICAL_DEVICE_TYPE_CPU` physical device that `driver`
/// enumerates, with its instance and optional validation messenger; `None`,
/// the instance destroyed, when it enumerates none. O(d) for d devices,
/// besides the driver's work.
fn find_cpu(driver: icd::Driver, validate: bool) -> Result<Option<Found>, String> {
    // SAFETY: the driver (or loader in validated CPU mode) stays loaded
    // for the process lifetime.
    let entry = unsafe { Entry::load(driver.get_instance_proc_addr) }
        .map_err(|missing| missing.to_string())?;
    let application = ApplicationInfo {
        application_name: c"faetype device tests".as_ptr(),
        api_version: API_VERSION_1_3,
        ..Default::default()
    };
    let mut validation = validate.then(Validation::new);
    let messenger_info = validation.as_ref().map(Validation::create_info);
    let layers = [VALIDATION_LAYER.as_ptr()];
    let extensions = [DEBUG_UTILS.as_ptr()];
    let info = InstanceCreateInfo {
        p_next: messenger_info
            .as_ref()
            .map_or(std::ptr::null(), |info| std::ptr::from_ref(info).cast()),
        application_info: &application,
        enabled_layer_count: if validate { layers.len() as u32 } else { 0 },
        enabled_layer_names: if validate {
            layers.as_ptr()
        } else {
            std::ptr::null()
        },
        enabled_extension_count: if validate { extensions.len() as u32 } else { 0 },
        enabled_extension_names: if validate {
            extensions.as_ptr()
        } else {
            std::ptr::null()
        },
        ..Default::default()
    };
    let mut instance = Instance::NULL;
    // SAFETY: `info`, `messenger_info`, and the callback state they point
    // to outlive the call.
    check("vkCreateInstance", unsafe {
        (entry.create_instance)(&info, std::ptr::null(), &mut instance)
    })?;
    // SAFETY: the instance was created with API version 1.3. A driver
    // that lacks a command leaks the instance and validation state, as it
    // lacks a way to destroy the instance.
    let functions = match unsafe { InstanceFunctions::load(&entry, instance) } {
        Ok(functions) => functions,
        Err(missing) => {
            std::mem::forget(validation);
            return Err(missing.to_string());
        }
    };
    if let Some(validation) = &mut validation {
        if let Err(error) = validation.attach(&entry, instance) {
            // SAFETY: the instance has no child objects left.
            unsafe { (functions.destroy_instance)(instance, std::ptr::null()) };
            return Err(error);
        }
    }
    let found = (|| {
        for physical in physical_devices(&functions, instance)? {
            let mut properties = PhysicalDeviceProperties2::default();
            // SAFETY: `properties` outlives the call.
            unsafe { (functions.get_physical_device_properties2)(physical, &mut properties) };
            if properties.properties.device_type == PHYSICAL_DEVICE_TYPE_CPU {
                return Ok(Some((physical, properties.properties)));
            }
        }
        Ok(None)
    })();
    match found {
        Ok(Some((physical, properties))) => Ok(Some(Found {
            instance,
            functions,
            validation,
            physical,
            properties,
            manifest: driver.manifest,
        })),
        other => {
            // SAFETY: the instance has no child objects other than
            // `validation`'s messenger.
            unsafe { destroy_instance_and_validation(&functions, instance, validation) };
            other.map(|_| None)
        }
    }
}

/// The instance's physical devices. O(d) for d devices.
fn physical_devices(
    functions: &InstanceFunctions,
    instance: Instance,
) -> Result<Vec<PhysicalDevice>, String> {
    let mut count = 0;
    // SAFETY: a null array asks for the count.
    check("vkEnumeratePhysicalDevices", unsafe {
        (functions.enumerate_physical_devices)(instance, &mut count, std::ptr::null_mut())
    })?;
    let mut devices = vec![PhysicalDevice::NULL; count as usize];
    // SAFETY: the array holds `count` handles.
    check("vkEnumeratePhysicalDevices", unsafe {
        (functions.enumerate_physical_devices)(instance, &mut count, devices.as_mut_ptr())
    })?;
    devices.truncate(count as usize);
    Ok(devices)
}

/// Whether `physical` supports the device extension `name`. O(e) for e
/// extensions.
fn has_extension(
    functions: &InstanceFunctions,
    physical: PhysicalDevice,
    name: &CStr,
) -> Result<bool, String> {
    let mut count = 0;
    // SAFETY: a null array asks for the count.
    check("vkEnumerateDeviceExtensionProperties", unsafe {
        (functions.enumerate_device_extension_properties)(
            physical,
            std::ptr::null(),
            &mut count,
            std::ptr::null_mut(),
        )
    })?;
    let empty = ExtensionProperties {
        extension_name: [0; MAX_EXTENSION_NAME_SIZE],
        spec_version: 0,
    };
    let mut extensions = vec![empty; count as usize];
    // SAFETY: the array holds `count` structures.
    check("vkEnumerateDeviceExtensionProperties", unsafe {
        (functions.enumerate_device_extension_properties)(
            physical,
            std::ptr::null(),
            &mut count,
            extensions.as_mut_ptr(),
        )
    })?;
    let name = name.to_string_lossy();
    Ok(extensions[..count as usize]
        .iter()
        .any(|extension| name_of(&extension.extension_name) == name))
}

/// The index of a family of `physical` with compute queues and no
/// graphics ones that takes `LOW` global priority. O(f) for f families.
fn compute_family(functions: &InstanceFunctions, physical: PhysicalDevice) -> Option<u32> {
    let mut count = 0;
    // SAFETY: a null array asks for the count.
    unsafe {
        (functions.get_physical_device_queue_family_properties2)(
            physical,
            &mut count,
            std::ptr::null_mut(),
        )
    };
    let mut priorities = vec![QueueFamilyGlobalPriorityProperties::default(); count as usize];
    let mut families: Vec<QueueFamilyProperties2> = priorities
        .iter_mut()
        .map(|priorities| QueueFamilyProperties2 {
            p_next: (priorities as *mut QueueFamilyGlobalPriorityProperties).cast(),
            ..Default::default()
        })
        .collect();
    // SAFETY: the array holds `count` structures, each chaining a
    // structure of an extension the device supports, all outliving the
    // call.
    unsafe {
        (functions.get_physical_device_queue_family_properties2)(
            physical,
            &mut count,
            families.as_mut_ptr(),
        )
    };
    (0..(count as usize).min(families.len()))
        .find(|&index| {
            let family = families[index].queue_family_properties;
            let priorities = &priorities[index];
            let listed = &priorities.priorities
                [..(priorities.priority_count as usize).min(MAX_GLOBAL_PRIORITY_SIZE)];
            family.queue_flags & QUEUE_COMPUTE != 0
                && family.queue_flags & QUEUE_GRAPHICS == 0
                && family.queue_count > 0
                && listed.contains(&QUEUE_GLOBAL_PRIORITY_LOW)
        })
        .map(|index| index as u32)
}

/// The index of any family of `physical` with compute queues (used in CPU
/// mode, where lavapipe exposes a single universal queue family). O(f) for
/// f families.
fn compute_family_any(functions: &InstanceFunctions, physical: PhysicalDevice) -> Option<u32> {
    let mut count = 0;
    // SAFETY: a null array asks for the count.
    unsafe {
        (functions.get_physical_device_queue_family_properties2)(
            physical,
            &mut count,
            std::ptr::null_mut(),
        )
    };
    let mut families = vec![QueueFamilyProperties2::default(); count as usize];
    // SAFETY: the array holds `count` structures, all outliving the call.
    unsafe {
        (functions.get_physical_device_queue_family_properties2)(
            physical,
            &mut count,
            families.as_mut_ptr(),
        )
    };
    (0..(count as usize).min(families.len()))
        .find(|&index| {
            let family = families[index].queue_family_properties;
            family.queue_flags & QUEUE_COMPUTE != 0 && family.queue_count > 0
        })
        .map(|index| index as u32)
}

/// Creates the device on `physical`, with `robustBufferAccess` and
/// `synchronization2`; returns it and the chosen queue family. On hardware
/// (`!cpu`), requires `VK_KHR_global_priority` and a compute-only family
/// that takes `LOW` global priority. On CPU (`cpu`), accepts any compute
/// queue family and enables no device extension. O(e + f) for e extensions
/// and f queue families, besides the driver's work.
fn device(
    functions: &InstanceFunctions,
    physical: PhysicalDevice,
    properties: &PhysicalDeviceProperties,
    cpu: bool,
) -> Result<(Device, u32), String> {
    if properties.api_version < API_VERSION_1_3 {
        return Err("the device is below Vulkan 1.3".into());
    }
    let family = if cpu {
        compute_family_any(functions, physical)
            .ok_or("the device has no queue family with compute support")?
    } else {
        if !has_extension(functions, physical, GLOBAL_PRIORITY)? {
            return Err("the device lacks VK_KHR_global_priority".into());
        }
        compute_family(functions, physical)
            .ok_or("the device has no compute-only queue family that takes LOW global priority")?
    };
    let mut synchronization2 = PhysicalDeviceSynchronization2Features::default();
    let mut features = PhysicalDeviceFeatures2 {
        p_next: (&raw mut synchronization2).cast(),
        ..Default::default()
    };
    // SAFETY: the chain outlives the call.
    unsafe { (functions.get_physical_device_features2)(physical, &mut features) };
    if features.features[ROBUST_BUFFER_ACCESS] != TRUE || synchronization2.synchronization2 != TRUE
    {
        return Err("the device lacks robustBufferAccess or synchronization2".into());
    }
    let mut synchronization2 = PhysicalDeviceSynchronization2Features {
        synchronization2: TRUE,
        ..Default::default()
    };
    let mut enabled = PhysicalDeviceFeatures2 {
        p_next: (&raw mut synchronization2).cast(),
        ..Default::default()
    };
    enabled.features[ROBUST_BUFFER_ACCESS] = TRUE;
    let low = DeviceQueueGlobalPriorityCreateInfo {
        global_priority: QUEUE_GLOBAL_PRIORITY_LOW,
        ..Default::default()
    };
    let priority = 0.0f32;
    let queue = DeviceQueueCreateInfo {
        p_next: if cpu {
            std::ptr::null()
        } else {
            (&raw const low).cast()
        },
        queue_family_index: family,
        queue_count: 1,
        queue_priorities: &priority,
        ..Default::default()
    };
    let extensions = [GLOBAL_PRIORITY.as_ptr()];
    let info = DeviceCreateInfo {
        p_next: (&raw const enabled).cast(),
        queue_create_info_count: 1,
        queue_create_infos: &queue,
        enabled_extension_count: if cpu { 0 } else { extensions.len() as u32 },
        enabled_extension_names: if cpu {
            std::ptr::null()
        } else {
            extensions.as_ptr()
        },
        ..Default::default()
    };
    let mut device = Device::NULL;
    // SAFETY: `info` and every structure it points to outlive the call.
    check("vkCreateDevice", unsafe {
        (functions.create_device)(physical, &info, std::ptr::null(), &mut device)
    })?;
    Ok((device, family))
}

/// A compute pipeline of a [`Gpu`], destroyed when it drops.
pub struct ComputePipeline<'a> {
    gpu: &'a Gpu,
    handle: Pipeline,
}

impl Drop for ComputePipeline<'_> {
    fn drop(&mut self) {
        let gpu = self.gpu;
        gpu.watchdog.guard("vkDestroyPipeline", CALL_LIMIT, || {
            // SAFETY: no pending submission uses the pipeline.
            unsafe { (gpu.functions.destroy_pipeline)(gpu.device, self.handle, std::ptr::null()) }
        });
    }
}

/// A buffer of a [`Gpu`] and its memory, mapped when host-visible, both
/// destroyed when it drops.
pub struct GpuBuffer<'a> {
    gpu: &'a Gpu,
    buffer: Buffer,
    memory: DeviceMemory,
    /// The mapping of a host-visible buffer's memory, else null.
    mapped: *mut u32,
    bytes: u64,
}

impl GpuBuffer<'_> {
    /// Its size in bytes.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Writes `words` at word `at` of a host-visible buffer. No pending
    /// submission may use it. O(w) for w words.
    pub fn write(&mut self, at: usize, words: &[u32]) {
        assert!(!self.mapped.is_null() && 4 * (at + words.len()) as u64 <= self.bytes);
        // SAFETY: the mapping holds the buffer's bytes, aligned to at
        // least `minMemoryMapAlignment`, 64 bytes, and no device access is
        // pending, so the host may write them.
        let mapped =
            unsafe { std::slice::from_raw_parts_mut(self.mapped, self.bytes as usize / 4) };
        mapped[at..at + words.len()].copy_from_slice(words);
    }

    /// The first `count` words of a host-visible buffer. O(w) for w
    /// words.
    pub fn read(&self, count: usize) -> Vec<u32> {
        assert!(!self.mapped.is_null() && 4 * count as u64 <= self.bytes);
        // SAFETY: as for `write`; the device's writes are visible to the
        // host after the submission's host barrier and fence wait, the
        // memory being host-coherent.
        unsafe { std::slice::from_raw_parts(self.mapped, count) }.to_vec()
    }
}

impl Drop for GpuBuffer<'_> {
    fn drop(&mut self) {
        let gpu = self.gpu;
        gpu.watchdog.guard("destroying a buffer", CALL_LIMIT, || {
            // SAFETY: no pending submission uses the buffer; freeing the
            // memory unmaps it; destroying null handles does nothing.
            unsafe {
                (gpu.functions.destroy_buffer)(gpu.device, self.buffer, std::ptr::null());
                (gpu.functions.free_memory)(gpu.device, self.memory, std::ptr::null());
            }
        });
    }
}

/// The commands of one submission, recorded in order.
pub struct Commands<'a> {
    gpu: &'a Gpu,
}

impl Commands<'_> {
    /// Fills the first `bytes` of `buffer`, a multiple of 4 above 0, with
    /// zeros.
    pub fn fill(&mut self, buffer: &GpuBuffer, bytes: u64) {
        assert!(bytes > 0 && bytes.is_multiple_of(4) && bytes <= buffer.bytes);
        let gpu = self.gpu;
        // SAFETY: the command buffer is recording; the range lies within
        // the buffer, a transfer destination.
        unsafe { (gpu.functions.cmd_fill_buffer)(gpu.commands, buffer.buffer, 0, bytes, 0) };
    }

    /// Copies `bytes` from byte `from` of `source` to byte `to` of
    /// `destination`.
    pub fn copy(
        &mut self,
        source: &GpuBuffer,
        from: u64,
        destination: &GpuBuffer,
        to: u64,
        bytes: u64,
    ) {
        assert!(bytes > 0 && from + bytes <= source.bytes && to + bytes <= destination.bytes);
        let gpu = self.gpu;
        let region = BufferCopy {
            src_offset: from,
            dst_offset: to,
            size: bytes,
        };
        // SAFETY: as for `fill`, the ranges within a transfer source and
        // a transfer destination.
        unsafe {
            (gpu.functions.cmd_copy_buffer)(
                gpu.commands,
                source.buffer,
                destination.buffer,
                1,
                &region,
            )
        };
    }

    /// A memory dependency from the `source` stages' `written` accesses
    /// to the `destination` stages' `accesses`.
    pub fn barrier(
        &mut self,
        source: Flags64,
        written: Flags64,
        destination: Flags64,
        accesses: Flags64,
    ) {
        let gpu = self.gpu;
        let barrier = MemoryBarrier2 {
            src_stage_mask: source,
            src_access_mask: written,
            dst_stage_mask: destination,
            dst_access_mask: accesses,
            ..Default::default()
        };
        let info = DependencyInfo {
            memory_barrier_count: 1,
            memory_barriers: &barrier,
            ..Default::default()
        };
        // SAFETY: as for `fill`; `info` outlives the call.
        unsafe { (gpu.functions.cmd_pipeline_barrier2)(gpu.commands, &info) };
    }

    /// Dispatches `groups` × 1 × 1 workgroups of `pipeline` with the push
    /// constants `push`.
    pub fn dispatch(
        &mut self,
        pipeline: &ComputePipeline,
        push: &[u8; PUSH_BYTES as usize],
        groups: u32,
    ) {
        let gpu = self.gpu;
        // SAFETY: as for `fill`; the pipeline is this context's, its
        // layout the bound set's, and the push range the layout's.
        unsafe {
            (gpu.functions.cmd_bind_pipeline)(
                gpu.commands,
                PIPELINE_BIND_POINT_COMPUTE,
                pipeline.handle,
            );
            (gpu.functions.cmd_push_constants)(
                gpu.commands,
                gpu.layout,
                SHADER_STAGE_COMPUTE,
                0,
                PUSH_BYTES,
                push.as_ptr().cast::<c_void>(),
            );
            (gpu.functions.cmd_dispatch)(gpu.commands, groups, 1, 1);
        }
    }
}
