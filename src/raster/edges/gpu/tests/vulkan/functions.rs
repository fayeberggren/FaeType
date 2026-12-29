//! Vulkan's commands as function-pointer tables: the global command the
//! device tests call, the instance's, and the device's, each looked up by
//! name through the driver's `vk_icdGetInstanceProcAddr` and the device's
//! `vkGetDeviceProcAddr`.

use std::ffi::{CStr, c_char, c_void};
use std::fmt;

use super::types::*;

pub type VoidFunction = unsafe extern "system" fn();
pub type GetInstanceProcAddr =
    unsafe extern "system" fn(Instance, *const c_char) -> Option<VoidFunction>;
type GetDeviceProcAddr = unsafe extern "system" fn(Device, *const c_char) -> Option<VoidFunction>;
pub type CreateDebugUtilsMessengerEXT = unsafe extern "system" fn(
    Instance,
    *const DebugUtilsMessengerCreateInfoEXT,
    *const c_void,
    *mut DebugUtilsMessengerEXT,
) -> ResultCode;
pub type DestroyDebugUtilsMessengerEXT =
    unsafe extern "system" fn(Instance, DebugUtilsMessengerEXT, *const c_void);

/// A command the driver does not provide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingCommand(pub &'static CStr);

impl fmt::Display for MissingCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the Vulkan driver lacks {}", self.0.to_string_lossy())
    }
}

/// Casts a looked-up command to its signature `F`.
///
/// # Safety
///
/// `F` must be the function-pointer type of the command looked up.
unsafe fn cast<F: Copy>(command: Option<VoidFunction>) -> Option<F> {
    const {
        assert!(size_of::<F>() == size_of::<VoidFunction>());
    }
    // SAFETY: F is a function pointer of the command's own signature, as
    // the caller guarantees, and the same size as the untyped pointer.
    command.map(|command| unsafe { std::mem::transmute_copy::<VoidFunction, F>(&command) })
}

// Looks each field's command up by name through `$get`, failing with
// `MissingCommand` for one the driver lacks.
macro_rules! load {
    ($table:ident, $get:expr, { $($field:ident: $name:literal,)* }) => {{
        let get = $get;
        $table {
            $(
                // SAFETY: the field's type is the command's signature.
                $field: unsafe { cast(get($name)) }.ok_or(MissingCommand($name))?,
            )*
        }
    }};
}

/// The global command the tests call.
#[derive(Clone, Copy)]
pub struct Entry {
    pub get_instance_proc_addr: GetInstanceProcAddr,
    pub create_instance: unsafe extern "system" fn(
        *const InstanceCreateInfo,
        *const c_void,
        *mut Instance,
    ) -> ResultCode,
}

impl Entry {
    /// Looks the global command up through `get_instance_proc_addr`.
    ///
    /// # Safety
    ///
    /// `get_instance_proc_addr` must be a negotiated driver's
    /// `vk_icdGetInstanceProcAddr` (or the loader's `vkGetInstanceProcAddr`
    /// in validated CPU mode), and its library must stay loaded while the
    /// table and everything looked up through it are used.
    pub unsafe fn load(
        get_instance_proc_addr: GetInstanceProcAddr,
    ) -> Result<Entry, MissingCommand> {
        Ok(Entry {
            get_instance_proc_addr,
            // SAFETY: a null instance asks for a global command, which the
            // driver resolves by name; the field's type is its signature.
            create_instance: unsafe {
                cast(get_instance_proc_addr(
                    Instance::NULL,
                    c"vkCreateInstance".as_ptr(),
                ))
            }
            .ok_or(MissingCommand(c"vkCreateInstance"))?,
        })
    }
}

/// The instance's commands the tests call, from Vulkan 1.1 and earlier.
#[derive(Clone, Copy)]
pub struct InstanceFunctions {
    pub destroy_instance: unsafe extern "system" fn(Instance, *const c_void),
    pub enumerate_physical_devices:
        unsafe extern "system" fn(Instance, *mut u32, *mut PhysicalDevice) -> ResultCode,
    pub get_physical_device_properties2:
        unsafe extern "system" fn(PhysicalDevice, *mut PhysicalDeviceProperties2),
    pub get_physical_device_features2:
        unsafe extern "system" fn(PhysicalDevice, *mut PhysicalDeviceFeatures2),
    pub get_physical_device_queue_family_properties2:
        unsafe extern "system" fn(PhysicalDevice, *mut u32, *mut QueueFamilyProperties2),
    pub get_physical_device_memory_properties:
        unsafe extern "system" fn(PhysicalDevice, *mut PhysicalDeviceMemoryProperties),
    pub enumerate_device_extension_properties: unsafe extern "system" fn(
        PhysicalDevice,
        *const c_char,
        *mut u32,
        *mut ExtensionProperties,
    ) -> ResultCode,
    pub create_device: unsafe extern "system" fn(
        PhysicalDevice,
        *const DeviceCreateInfo,
        *const c_void,
        *mut Device,
    ) -> ResultCode,
    pub get_device_proc_addr: GetDeviceProcAddr,
}

impl InstanceFunctions {
    /// Looks `instance`'s commands up.
    ///
    /// # Safety
    ///
    /// `entry` must be loaded as [`Entry::load`] requires, and `instance`
    /// one it created with API version 1.1 or later.
    pub unsafe fn load(
        entry: &Entry,
        instance: Instance,
    ) -> Result<InstanceFunctions, MissingCommand> {
        let get = |name: &'static CStr| {
            // SAFETY: the driver resolves the instance's commands by name.
            unsafe { (entry.get_instance_proc_addr)(instance, name.as_ptr()) }
        };
        Ok(load!(InstanceFunctions, get, {
            destroy_instance: c"vkDestroyInstance",
            enumerate_physical_devices: c"vkEnumeratePhysicalDevices",
            get_physical_device_properties2: c"vkGetPhysicalDeviceProperties2",
            get_physical_device_features2: c"vkGetPhysicalDeviceFeatures2",
            get_physical_device_queue_family_properties2:
                c"vkGetPhysicalDeviceQueueFamilyProperties2",
            get_physical_device_memory_properties: c"vkGetPhysicalDeviceMemoryProperties",
            enumerate_device_extension_properties: c"vkEnumerateDeviceExtensionProperties",
            create_device: c"vkCreateDevice",
            get_device_proc_addr: c"vkGetDeviceProcAddr",
        }))
    }

    /// Looks the `VK_EXT_debug_utils` messenger commands up on `instance`.
    ///
    /// # Safety
    ///
    /// `entry` must be loaded as [`Entry::load`] requires, and `instance`
    /// one it created with `VK_EXT_debug_utils` enabled.
    pub unsafe fn load_debug_utils(
        entry: &Entry,
        instance: Instance,
    ) -> Result<(CreateDebugUtilsMessengerEXT, DestroyDebugUtilsMessengerEXT), MissingCommand> {
        let get = |name: &'static CStr| {
            // SAFETY: the loader resolves the instance's extension commands
            // by name.
            unsafe { (entry.get_instance_proc_addr)(instance, name.as_ptr()) }
        };
        // SAFETY: each type matches the command's Vulkan signature.
        let create = unsafe { cast(get(c"vkCreateDebugUtilsMessengerEXT")) }
            .ok_or(MissingCommand(c"vkCreateDebugUtilsMessengerEXT"))?;
        // SAFETY: as above.
        let destroy = unsafe { cast(get(c"vkDestroyDebugUtilsMessengerEXT")) }
            .ok_or(MissingCommand(c"vkDestroyDebugUtilsMessengerEXT"))?;
        Ok((create, destroy))
    }
}

/// The device's commands the tests call, from Vulkan 1.3 and earlier.
#[derive(Clone, Copy)]
pub struct DeviceFunctions {
    pub destroy_device: unsafe extern "system" fn(Device, *const c_void),
    pub get_device_queue: unsafe extern "system" fn(Device, u32, u32, *mut Queue),
    pub create_buffer: unsafe extern "system" fn(
        Device,
        *const BufferCreateInfo,
        *const c_void,
        *mut Buffer,
    ) -> ResultCode,
    pub destroy_buffer: unsafe extern "system" fn(Device, Buffer, *const c_void),
    pub get_buffer_memory_requirements:
        unsafe extern "system" fn(Device, Buffer, *mut MemoryRequirements),
    pub allocate_memory: unsafe extern "system" fn(
        Device,
        *const MemoryAllocateInfo,
        *const c_void,
        *mut DeviceMemory,
    ) -> ResultCode,
    pub free_memory: unsafe extern "system" fn(Device, DeviceMemory, *const c_void),
    pub bind_buffer_memory:
        unsafe extern "system" fn(Device, Buffer, DeviceMemory, DeviceSize) -> ResultCode,
    pub map_memory: unsafe extern "system" fn(
        Device,
        DeviceMemory,
        DeviceSize,
        DeviceSize,
        Flags,
        *mut *mut c_void,
    ) -> ResultCode,
    pub create_shader_module: unsafe extern "system" fn(
        Device,
        *const ShaderModuleCreateInfo,
        *const c_void,
        *mut ShaderModule,
    ) -> ResultCode,
    pub destroy_shader_module: unsafe extern "system" fn(Device, ShaderModule, *const c_void),
    pub create_descriptor_set_layout: unsafe extern "system" fn(
        Device,
        *const DescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut DescriptorSetLayout,
    ) -> ResultCode,
    pub destroy_descriptor_set_layout:
        unsafe extern "system" fn(Device, DescriptorSetLayout, *const c_void),
    pub create_pipeline_layout: unsafe extern "system" fn(
        Device,
        *const PipelineLayoutCreateInfo,
        *const c_void,
        *mut PipelineLayout,
    ) -> ResultCode,
    pub destroy_pipeline_layout: unsafe extern "system" fn(Device, PipelineLayout, *const c_void),
    pub create_compute_pipelines: unsafe extern "system" fn(
        Device,
        PipelineCache,
        u32,
        *const ComputePipelineCreateInfo,
        *const c_void,
        *mut Pipeline,
    ) -> ResultCode,
    pub destroy_pipeline: unsafe extern "system" fn(Device, Pipeline, *const c_void),
    pub create_descriptor_pool: unsafe extern "system" fn(
        Device,
        *const DescriptorPoolCreateInfo,
        *const c_void,
        *mut DescriptorPool,
    ) -> ResultCode,
    pub destroy_descriptor_pool: unsafe extern "system" fn(Device, DescriptorPool, *const c_void),
    pub allocate_descriptor_sets: unsafe extern "system" fn(
        Device,
        *const DescriptorSetAllocateInfo,
        *mut DescriptorSet,
    ) -> ResultCode,
    pub update_descriptor_sets:
        unsafe extern "system" fn(Device, u32, *const WriteDescriptorSet, u32, *const c_void),
    pub create_command_pool: unsafe extern "system" fn(
        Device,
        *const CommandPoolCreateInfo,
        *const c_void,
        *mut CommandPool,
    ) -> ResultCode,
    pub destroy_command_pool: unsafe extern "system" fn(Device, CommandPool, *const c_void),
    pub reset_command_pool: unsafe extern "system" fn(Device, CommandPool, Flags) -> ResultCode,
    pub allocate_command_buffers: unsafe extern "system" fn(
        Device,
        *const CommandBufferAllocateInfo,
        *mut CommandBuffer,
    ) -> ResultCode,
    pub begin_command_buffer:
        unsafe extern "system" fn(CommandBuffer, *const CommandBufferBeginInfo) -> ResultCode,
    pub end_command_buffer: unsafe extern "system" fn(CommandBuffer) -> ResultCode,
    pub cmd_bind_pipeline: unsafe extern "system" fn(CommandBuffer, i32, Pipeline),
    pub cmd_bind_descriptor_sets: unsafe extern "system" fn(
        CommandBuffer,
        i32,
        PipelineLayout,
        u32,
        u32,
        *const DescriptorSet,
        u32,
        *const u32,
    ),
    pub cmd_push_constants:
        unsafe extern "system" fn(CommandBuffer, PipelineLayout, Flags, u32, u32, *const c_void),
    pub cmd_dispatch: unsafe extern "system" fn(CommandBuffer, u32, u32, u32),
    pub cmd_fill_buffer:
        unsafe extern "system" fn(CommandBuffer, Buffer, DeviceSize, DeviceSize, u32),
    pub cmd_copy_buffer:
        unsafe extern "system" fn(CommandBuffer, Buffer, Buffer, u32, *const BufferCopy),
    pub cmd_pipeline_barrier2: unsafe extern "system" fn(CommandBuffer, *const DependencyInfo),
    pub create_fence: unsafe extern "system" fn(
        Device,
        *const FenceCreateInfo,
        *const c_void,
        *mut Fence,
    ) -> ResultCode,
    pub destroy_fence: unsafe extern "system" fn(Device, Fence, *const c_void),
    pub reset_fences: unsafe extern "system" fn(Device, u32, *const Fence) -> ResultCode,
    pub wait_for_fences:
        unsafe extern "system" fn(Device, u32, *const Fence, Bool32, u64) -> ResultCode,
    pub queue_submit2:
        unsafe extern "system" fn(Queue, u32, *const SubmitInfo2, Fence) -> ResultCode,
}

impl DeviceFunctions {
    /// Looks `device`'s commands up.
    ///
    /// # Safety
    ///
    /// `instance` must be loaded as [`InstanceFunctions::load`] requires,
    /// and `device` a Vulkan 1.3 device created from it.
    pub unsafe fn load(
        instance: &InstanceFunctions,
        device: Device,
    ) -> Result<DeviceFunctions, MissingCommand> {
        let get = |name: &'static CStr| {
            // SAFETY: the driver resolves the device's commands by name.
            unsafe { (instance.get_device_proc_addr)(device, name.as_ptr()) }
        };
        Ok(load!(DeviceFunctions, get, {
            destroy_device: c"vkDestroyDevice",
            get_device_queue: c"vkGetDeviceQueue",
            create_buffer: c"vkCreateBuffer",
            destroy_buffer: c"vkDestroyBuffer",
            get_buffer_memory_requirements: c"vkGetBufferMemoryRequirements",
            allocate_memory: c"vkAllocateMemory",
            free_memory: c"vkFreeMemory",
            bind_buffer_memory: c"vkBindBufferMemory",
            map_memory: c"vkMapMemory",
            create_shader_module: c"vkCreateShaderModule",
            destroy_shader_module: c"vkDestroyShaderModule",
            create_descriptor_set_layout: c"vkCreateDescriptorSetLayout",
            destroy_descriptor_set_layout: c"vkDestroyDescriptorSetLayout",
            create_pipeline_layout: c"vkCreatePipelineLayout",
            destroy_pipeline_layout: c"vkDestroyPipelineLayout",
            create_compute_pipelines: c"vkCreateComputePipelines",
            destroy_pipeline: c"vkDestroyPipeline",
            create_descriptor_pool: c"vkCreateDescriptorPool",
            destroy_descriptor_pool: c"vkDestroyDescriptorPool",
            allocate_descriptor_sets: c"vkAllocateDescriptorSets",
            update_descriptor_sets: c"vkUpdateDescriptorSets",
            create_command_pool: c"vkCreateCommandPool",
            destroy_command_pool: c"vkDestroyCommandPool",
            reset_command_pool: c"vkResetCommandPool",
            allocate_command_buffers: c"vkAllocateCommandBuffers",
            begin_command_buffer: c"vkBeginCommandBuffer",
            end_command_buffer: c"vkEndCommandBuffer",
            cmd_bind_pipeline: c"vkCmdBindPipeline",
            cmd_bind_descriptor_sets: c"vkCmdBindDescriptorSets",
            cmd_push_constants: c"vkCmdPushConstants",
            cmd_dispatch: c"vkCmdDispatch",
            cmd_fill_buffer: c"vkCmdFillBuffer",
            cmd_copy_buffer: c"vkCmdCopyBuffer",
            cmd_pipeline_barrier2: c"vkCmdPipelineBarrier2",
            create_fence: c"vkCreateFence",
            destroy_fence: c"vkDestroyFence",
            reset_fences: c"vkResetFences",
            wait_for_fences: c"vkWaitForFences",
            queue_submit2: c"vkQueueSubmit2",
        }))
    }
}
