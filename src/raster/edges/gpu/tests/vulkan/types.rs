//! Vulkan's handles, enumerants, flags, and structures, as `vulkan_core.h`
//! 1.4.363 declares them, for the compute subset the device tests use.
//! Names drop the `Vk` and `VK_` prefixes and fields are in snake case;
//! layouts and values are the C header's.

use std::ffi::{c_char, c_void};

pub type Bool32 = u32;
pub type DeviceSize = u64;
pub type Flags = u32;
pub type Flags64 = u64;
/// `VkResult`.
pub type ResultCode = i32;
pub type StructureType = i32;

pub const FALSE: Bool32 = 0;
pub const TRUE: Bool32 = 1;

/// `VK_MAKE_API_VERSION(0, major, minor, 0)`.
pub const fn api_version(major: u32, minor: u32) -> u32 {
    (major << 22) | (minor << 12)
}

pub const API_VERSION_1_3: u32 = api_version(1, 3);

// Dispatchable handles are pointers to driver objects. They are neither
// `Send` nor `Sync`, so a context holding them stays on one thread, which
// keeps every call's external synchronisation.
macro_rules! dispatchable {
    ($($name:ident),* $(,)?) => {$(
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name(pub *mut c_void);

        impl $name {
            pub const NULL: $name = $name(std::ptr::null_mut());
        }
    )*};
}

dispatchable!(Instance, PhysicalDevice, Device, Queue, CommandBuffer);

// Non-dispatchable handles are 64-bit values on every platform.
macro_rules! non_dispatchable {
    ($($name:ident),* $(,)?) => {$(
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name(pub u64);

        impl $name {
            pub const NULL: $name = $name(0);
        }
    )*};
}

non_dispatchable!(
    Buffer,
    CommandPool,
    DebugUtilsMessengerEXT,
    DescriptorPool,
    DescriptorSet,
    DescriptorSetLayout,
    DeviceMemory,
    Fence,
    Pipeline,
    PipelineCache,
    PipelineLayout,
    ShaderModule,
);

// VkResult
pub const SUCCESS: ResultCode = 0;
pub const TIMEOUT: ResultCode = 2;
pub const ERROR_DEVICE_LOST: ResultCode = -4;

// VkMemoryPropertyFlagBits
pub const MEMORY_PROPERTY_DEVICE_LOCAL: Flags = 0x1;
pub const MEMORY_PROPERTY_HOST_VISIBLE: Flags = 0x2;
pub const MEMORY_PROPERTY_HOST_COHERENT: Flags = 0x4;
pub const MEMORY_PROPERTY_HOST_CACHED: Flags = 0x8;

// VkPhysicalDeviceType
pub const PHYSICAL_DEVICE_TYPE_CPU: i32 = 4;

// VkQueueFlagBits
pub const QUEUE_GRAPHICS: Flags = 0x1;
pub const QUEUE_COMPUTE: Flags = 0x2;

// VkQueueGlobalPriority
pub const QUEUE_GLOBAL_PRIORITY_LOW: i32 = 128;

// VkDebugUtilsMessageSeverityFlagBitsEXT
pub const DEBUG_UTILS_MESSAGE_SEVERITY_WARNING: Flags = 0x100;
pub const DEBUG_UTILS_MESSAGE_SEVERITY_ERROR: Flags = 0x1000;

// VkDebugUtilsMessageTypeFlagBitsEXT
pub const DEBUG_UTILS_MESSAGE_TYPE_GENERAL: Flags = 0x1;
pub const DEBUG_UTILS_MESSAGE_TYPE_VALIDATION: Flags = 0x2;

// VkBufferUsageFlagBits
pub const BUFFER_USAGE_TRANSFER_SRC: Flags = 0x1;
pub const BUFFER_USAGE_TRANSFER_DST: Flags = 0x2;
pub const BUFFER_USAGE_STORAGE_BUFFER: Flags = 0x20;

// VkSharingMode
pub const SHARING_MODE_EXCLUSIVE: i32 = 0;

// Command pools and buffers
pub const COMMAND_BUFFER_LEVEL_PRIMARY: i32 = 0;
pub const COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT: Flags = 0x1;

// Pipelines and descriptors
pub const SHADER_STAGE_COMPUTE: Flags = 0x20;
pub const PIPELINE_BIND_POINT_COMPUTE: i32 = 1;
pub const DESCRIPTOR_TYPE_STORAGE_BUFFER: i32 = 7;

// VkPipelineStageFlagBits2
pub const PIPELINE_STAGE_2_COMPUTE_SHADER: Flags64 = 0x800;
/// Every transfer command: copies and fills among them.
pub const PIPELINE_STAGE_2_ALL_TRANSFER: Flags64 = 0x1000;
pub const PIPELINE_STAGE_2_HOST: Flags64 = 0x4000;

// VkAccessFlagBits2
pub const ACCESS_2_TRANSFER_READ: Flags64 = 0x800;
pub const ACCESS_2_TRANSFER_WRITE: Flags64 = 0x1000;
pub const ACCESS_2_HOST_READ: Flags64 = 0x2000;
pub const ACCESS_2_SHADER_STORAGE_READ: Flags64 = 0x2_0000_0000;
pub const ACCESS_2_SHADER_STORAGE_WRITE: Flags64 = 0x4_0000_0000;

pub const MAX_EXTENSION_NAME_SIZE: usize = 256;
pub const MAX_PHYSICAL_DEVICE_NAME_SIZE: usize = 256;
pub const UUID_SIZE: usize = 16;
pub const MAX_MEMORY_TYPES: usize = 32;
pub const MAX_MEMORY_HEAPS: usize = 16;
pub const MAX_GLOBAL_PRIORITY_SIZE: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Extent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ApplicationInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub application_name: *const c_char,
    pub application_version: u32,
    pub engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InstanceCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub application_info: *const ApplicationInfo,
    pub enabled_layer_count: u32,
    pub enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExtensionProperties {
    pub extension_name: [c_char; MAX_EXTENSION_NAME_SIZE],
    pub spec_version: u32,
}

/// `VkPhysicalDeviceProperties`. The limits and sparse properties stay
/// opaque at their C sizes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: i32,
    pub device_name: [c_char; MAX_PHYSICAL_DEVICE_NAME_SIZE],
    pub pipeline_cache_uuid: [u8; UUID_SIZE],
    /// `VkPhysicalDeviceLimits`: 504 bytes, 8-byte aligned.
    pub limits: [u64; 63],
    /// `VkPhysicalDeviceSparseProperties`: five `VkBool32`s.
    pub sparse_properties: [Bool32; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DebugUtilsMessengerCallbackDataEXT {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub p_message_id_name: *const c_char,
    pub message_id_number: i32,
    pub p_message: *const c_char,
    pub queue_label_count: u32,
    pub p_queue_labels: *const c_void,
    pub cmd_buf_label_count: u32,
    pub p_cmd_buf_labels: *const c_void,
    pub object_count: u32,
    pub p_objects: *const c_void,
}

pub type DebugUtilsMessengerCallbackEXT = unsafe extern "system" fn(
    Flags,
    Flags,
    *const DebugUtilsMessengerCallbackDataEXT,
    *mut c_void,
) -> Bool32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DebugUtilsMessengerCreateInfoEXT {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub message_severity: Flags,
    pub message_type: Flags,
    pub pfn_user_callback: Option<DebugUtilsMessengerCallbackEXT>,
    pub p_user_data: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceProperties2 {
    pub s_type: StructureType,
    pub p_next: *mut c_void,
    pub properties: PhysicalDeviceProperties,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceDrmPropertiesEXT {
    pub s_type: StructureType,
    pub p_next: *mut c_void,
    pub has_primary: Bool32,
    pub has_render: Bool32,
    pub primary_major: i64,
    pub primary_minor: i64,
    pub render_major: i64,
    pub render_minor: i64,
}

/// `VkPhysicalDeviceFeatures2`, its `VkPhysicalDeviceFeatures` as the 55
/// `VkBool32`s in the header's order; the first is `robustBufferAccess`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceFeatures2 {
    pub s_type: StructureType,
    pub p_next: *mut c_void,
    pub features: [Bool32; 55],
}

/// The index of `robustBufferAccess` in [`PhysicalDeviceFeatures2::features`].
pub const ROBUST_BUFFER_ACCESS: usize = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceSynchronization2Features {
    pub s_type: StructureType,
    pub p_next: *mut c_void,
    pub synchronization2: Bool32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QueueFamilyProperties {
    pub queue_flags: Flags,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: Extent3D,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QueueFamilyProperties2 {
    pub s_type: StructureType,
    pub p_next: *mut c_void,
    pub queue_family_properties: QueueFamilyProperties,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QueueFamilyGlobalPriorityProperties {
    pub s_type: StructureType,
    pub p_next: *mut c_void,
    pub priority_count: u32,
    pub priorities: [i32; MAX_GLOBAL_PRIORITY_SIZE],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryType {
    pub property_flags: Flags,
    pub heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryHeap {
    pub size: DeviceSize,
    pub flags: Flags,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [MemoryType; MAX_MEMORY_TYPES],
    pub memory_heap_count: u32,
    pub memory_heaps: [MemoryHeap; MAX_MEMORY_HEAPS],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeviceQueueCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub queue_priorities: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeviceQueueGlobalPriorityCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub global_priority: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeviceCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub queue_create_info_count: u32,
    pub queue_create_infos: *const DeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub enabled_extension_names: *const *const c_char,
    /// `const VkPhysicalDeviceFeatures*`, always null: features go in the
    /// `p_next` chain.
    pub enabled_features: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BufferCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub size: DeviceSize,
    pub usage: Flags,
    pub sharing_mode: i32,
    pub queue_family_index_count: u32,
    pub queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryRequirements {
    pub size: DeviceSize,
    pub alignment: DeviceSize,
    pub memory_type_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryAllocateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub allocation_size: DeviceSize,
    pub memory_type_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShaderModuleCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    /// In bytes.
    pub code_size: usize,
    pub code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: i32,
    pub descriptor_count: u32,
    pub stage_flags: Flags,
    /// `const VkSampler*`, null without immutable samplers.
    pub immutable_samplers: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorSetLayoutCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub binding_count: u32,
    pub bindings: *const DescriptorSetLayoutBinding,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PushConstantRange {
    pub stage_flags: Flags,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineLayoutCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub set_layout_count: u32,
    pub set_layouts: *const DescriptorSetLayout,
    pub push_constant_range_count: u32,
    pub push_constant_ranges: *const PushConstantRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineShaderStageCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub stage: Flags,
    pub module: ShaderModule,
    pub name: *const c_char,
    /// `const VkSpecializationInfo*`, null without specialisation.
    pub specialization_info: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ComputePipelineCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub stage: PipelineShaderStageCreateInfo,
    pub layout: PipelineLayout,
    pub base_pipeline_handle: Pipeline,
    pub base_pipeline_index: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DescriptorPoolSize {
    pub descriptor_type: i32,
    pub descriptor_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorPoolCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub pool_sizes: *const DescriptorPoolSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorSetAllocateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub descriptor_pool: DescriptorPool,
    pub descriptor_set_count: u32,
    pub set_layouts: *const DescriptorSetLayout,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DescriptorBufferInfo {
    pub buffer: Buffer,
    pub offset: DeviceSize,
    pub range: DeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WriteDescriptorSet {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub dst_set: DescriptorSet,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: i32,
    /// `const VkDescriptorImageInfo*`, null for buffer descriptors.
    pub image_info: *const c_void,
    pub buffer_info: *const DescriptorBufferInfo,
    /// `const VkBufferView*`, null for buffer descriptors.
    pub texel_buffer_view: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CommandPoolCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub queue_family_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CommandBufferAllocateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub command_pool: CommandPool,
    pub level: i32,
    pub command_buffer_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CommandBufferBeginInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    /// `const VkCommandBufferInheritanceInfo*`, null for primary buffers.
    pub inheritance_info: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BufferCopy {
    pub src_offset: DeviceSize,
    pub dst_offset: DeviceSize,
    pub size: DeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryBarrier2 {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub src_stage_mask: Flags64,
    pub src_access_mask: Flags64,
    pub dst_stage_mask: Flags64,
    pub dst_access_mask: Flags64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DependencyInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub dependency_flags: Flags,
    pub memory_barrier_count: u32,
    pub memory_barriers: *const MemoryBarrier2,
    pub buffer_memory_barrier_count: u32,
    /// `const VkBufferMemoryBarrier2*`, null without buffer barriers.
    pub buffer_memory_barriers: *const c_void,
    pub image_memory_barrier_count: u32,
    /// `const VkImageMemoryBarrier2*`, null without image barriers.
    pub image_memory_barriers: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FenceCreateInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CommandBufferSubmitInfo {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub command_buffer: CommandBuffer,
    pub device_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SubmitInfo2 {
    pub s_type: StructureType,
    pub p_next: *const c_void,
    pub flags: Flags,
    pub wait_semaphore_info_count: u32,
    /// `const VkSemaphoreSubmitInfo*`, null without waits.
    pub wait_semaphore_infos: *const c_void,
    pub command_buffer_info_count: u32,
    pub command_buffer_infos: *const CommandBufferSubmitInfo,
    pub signal_semaphore_info_count: u32,
    /// `const VkSemaphoreSubmitInfo*`, null without signals.
    pub signal_semaphore_infos: *const c_void,
}

// Every structure above that starts with `sType` defaults to its own
// structure type with every other field zero or null.
macro_rules! structure_types {
    ($($name:ident = $value:expr,)*) => {$(
        impl Default for $name {
            fn default() -> $name {
                // SAFETY: every field is an integer, a raw pointer, a
                // handle, a nullable function pointer (`Option<fn>`), or an
                // array or structure of them, for all of which all-zero
                // bytes are a valid value.
                let mut value: $name = unsafe { std::mem::zeroed() };
                value.s_type = $value;
                value
            }
        }
    )*};
}

structure_types! {
    ApplicationInfo = 0,
    InstanceCreateInfo = 1,
    DeviceQueueCreateInfo = 2,
    DeviceCreateInfo = 3,
    MemoryAllocateInfo = 5,
    FenceCreateInfo = 8,
    BufferCreateInfo = 12,
    ShaderModuleCreateInfo = 16,
    PipelineShaderStageCreateInfo = 18,
    ComputePipelineCreateInfo = 29,
    PipelineLayoutCreateInfo = 30,
    DescriptorSetLayoutCreateInfo = 32,
    DescriptorPoolCreateInfo = 33,
    DescriptorSetAllocateInfo = 34,
    WriteDescriptorSet = 35,
    CommandPoolCreateInfo = 39,
    CommandBufferAllocateInfo = 40,
    CommandBufferBeginInfo = 42,
    PhysicalDeviceFeatures2 = 1_000_059_000,
    PhysicalDeviceProperties2 = 1_000_059_001,
    QueueFamilyProperties2 = 1_000_059_005,
    DebugUtilsMessengerCreateInfoEXT = 1_000_128_004,
    DeviceQueueGlobalPriorityCreateInfo = 1_000_174_000,
    MemoryBarrier2 = 1_000_314_000,
    DependencyInfo = 1_000_314_003,
    SubmitInfo2 = 1_000_314_004,
    CommandBufferSubmitInfo = 1_000_314_006,
    PhysicalDeviceSynchronization2Features = 1_000_314_007,
    PhysicalDeviceDrmPropertiesEXT = 1_000_353_000,
    QueueFamilyGlobalPriorityProperties = 1_000_388_001,
}
