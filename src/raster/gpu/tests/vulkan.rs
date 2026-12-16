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
//! - It opens only the device whose DRM render node the caller names, and
//!   submits only to a compute-only queue family, never to the graphics
//!   queue a compositor renders on. Its queue's `LOW` global priority only
//!   orders its jobs after others still waiting to reach the hardware.
//! - It enables `robustBufferAccess`, so a storage-buffer access out of
//!   bounds touches no memory but the bound buffer's.
//! - It binds the input and scratch buffers for each submission, borrowed
//!   until it has finished, and checks every fill and copy against its
//!   buffers' sizes, which robustness does not cover.
//! - It aborts the process when a submission fails, the device is lost, or
//!   a submission has not finished [`FENCE_TIMEOUT`] after it started,
//!   well before amdgpu's 2 s job timeout, and a [`Watchdog`] aborts it
//!   when any call into the driver outlives its limit, so a hung
//!   submission never leaves the process waiting or submitting more.

mod functions;
mod icd;
mod tests;
mod types;
mod watchdog;

use std::ffi::{CStr, c_char, c_void};
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use functions::{DeviceFunctions, Entry, InstanceFunctions};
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

/// How much longer than [`FENCE_TIMEOUT`] the watchdog lets the wait
/// itself take.
const WAIT_MARGIN: Duration = Duration::from_millis(500);

/// How long any other call into the driver, or the whole of opening or
/// closing a device, may take before the watchdog aborts the process.
pub const CALL_LIMIT: Duration = Duration::from_secs(10);

/// The extension that sets a queue's global priority.
const GLOBAL_PRIORITY: &CStr = c"VK_KHR_global_priority";

/// The extension that gives a device's DRM nodes.
const PHYSICAL_DEVICE_DRM: &CStr = c"VK_EXT_physical_device_drm";

/// A device, its compute queue, and the coverage kernels' layout. Every
/// handle that is not null is destroyed when it drops.
pub struct Gpu {
    watchdog: Watchdog,
    instance: Instance,
    instance_functions: InstanceFunctions,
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

/// An instance of one driver and its physical device at the render node.
struct Found {
    instance: Instance,
    functions: InstanceFunctions,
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
                    Ok(Some(found)) => return Gpu::create(found, watchdog.clone()),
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

    /// Creates the device on `found`'s physical device and the objects
    /// every submission shares, taking `found`'s instance either way.
    fn create(found: Found, watchdog: Watchdog) -> Result<Gpu, String> {
        let Found {
            instance,
            functions: instance_functions,
            physical,
            properties,
            manifest,
        } = found;
        let destroy_instance = || {
            // SAFETY: the instance has no child objects left.
            unsafe { (instance_functions.destroy_instance)(instance, std::ptr::null()) }
        };
        let version = properties.driver_version;
        let name = format!(
            "{}, driver version {}.{}.{}, through {}",
            name_of(&properties.device_name),
            version >> 22,
            (version >> 12) & 0x3ff,
            version & 0xfff,
            manifest.display()
        );
        let device = match device(&instance_functions, physical, &properties) {
            Ok(device) => device,
            Err(error) => {
                destroy_instance();
                return Err(format!("{name}: {error}"));
            }
        };
        // SAFETY: the device was created with Vulkan 1.3 from this
        // instance.
        let functions = match unsafe { DeviceFunctions::load(&instance_functions, device.0) } {
            Ok(functions) => functions,
            // The device leaks: without the driver's vkDestroyDevice it
            // cannot be destroyed, and the process ends with the test.
            Err(missing) => return Err(format!("{name}: {missing}")),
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
        gpu.shared_objects(device.1)
            .map_err(|error| format!("{}: {error}", gpu.name))?;
        Ok(gpu)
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
        })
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
            unsafe { (f.get_buffer_memory_requirements)(device, buffer.buffer, &mut requirements) };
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
        })
    }

    /// Points the descriptor set at the whole of `input` and `scratch`,
    /// records the commands `record` gives into the command buffer with
    /// the set bound, submits them, and waits for them, so both buffers
    /// stay borrowed until the device has finished with them; aborts the
    /// process when the submission fails, the device is lost, or the
    /// submission has not finished [`FENCE_TIMEOUT`] after it started.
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
        let deadline = Instant::now() + FENCE_TIMEOUT;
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
            .guard("vkWaitForFences", FENCE_TIMEOUT + WAIT_MARGIN, || {
                // SAFETY: the fence is this device's.
                unsafe { (f.wait_for_fences)(device, 1, &self.fence, TRUE, timeout) }
            });
        match waited {
            SUCCESS if Instant::now() > deadline => watchdog::abort(&format!(
                "{}: a submission finished, but later than {FENCE_TIMEOUT:?} after it \
                 started, so the kernel may have reset it",
                self.name
            )),
            SUCCESS => {}
            TIMEOUT => watchdog::abort(&format!(
                "{}: a submission did not finish within {FENCE_TIMEOUT:?}",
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
        })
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
                (self.instance_functions.destroy_instance)(self.instance, std::ptr::null());
            }
        });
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

/// Creates the device on `physical`, with one queue of a compute-only
/// family at `LOW` global priority, `robustBufferAccess`, and
/// `synchronization2`; returns it and the family. O(e + f) for e
/// extensions and f queue families, besides the driver's work.
fn device(
    functions: &InstanceFunctions,
    physical: PhysicalDevice,
    properties: &PhysicalDeviceProperties,
) -> Result<(Device, u32), String> {
    if properties.api_version < API_VERSION_1_3 {
        return Err("the device is below Vulkan 1.3".into());
    }
    if !has_extension(functions, physical, GLOBAL_PRIORITY)? {
        return Err("the device lacks VK_KHR_global_priority".into());
    }
    let family = compute_family(functions, physical)
        .ok_or("the device has no compute-only queue family that takes LOW global priority")?;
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
        p_next: (&raw const low).cast(),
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
        enabled_extension_count: extensions.len() as u32,
        enabled_extension_names: extensions.as_ptr(),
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
