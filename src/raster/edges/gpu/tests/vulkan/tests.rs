//! The bindings' structure layouts and enumerants against `vulkan_core.h`
//! 1.4.363, from which a C program printed these sizes, alignments,
//! offsets, and values, and the watchdog's abort, in a child process of
//! the test binary. None of them opens a device.

use std::mem::{align_of, offset_of, size_of};
use std::os::unix::process::ExitStatusExt;
use std::process::Command;
use std::time::{Duration, Instant};

use super::types::*;
use super::{
    Gpu, Validation, ValidationState, Watchdog, icd, parse_thread_count, validation_callback,
};

#[test]
fn structure_layouts_match_vulkan_core_h() {
    assert_eq!((size_of::<Extent3D>(), align_of::<Extent3D>()), (12, 4));
    assert_eq!(
        (size_of::<ApplicationInfo>(), align_of::<ApplicationInfo>()),
        (48, 8)
    );
    assert_eq!(offset_of!(ApplicationInfo, application_name), 16);
    assert_eq!(offset_of!(ApplicationInfo, api_version), 44);
    assert_eq!(
        (
            size_of::<InstanceCreateInfo>(),
            align_of::<InstanceCreateInfo>()
        ),
        (64, 8)
    );
    assert_eq!(offset_of!(InstanceCreateInfo, application_info), 24);
    assert_eq!(offset_of!(InstanceCreateInfo, enabled_extension_names), 56);
    assert_eq!(
        (
            size_of::<ExtensionProperties>(),
            align_of::<ExtensionProperties>()
        ),
        (260, 4)
    );
    assert_eq!(offset_of!(ExtensionProperties, spec_version), 256);
    assert_eq!(
        (
            size_of::<PhysicalDeviceProperties>(),
            align_of::<PhysicalDeviceProperties>()
        ),
        (824, 8)
    );
    assert_eq!(offset_of!(PhysicalDeviceProperties, device_name), 20);
    assert_eq!(offset_of!(PhysicalDeviceProperties, limits), 296);
    assert_eq!(offset_of!(PhysicalDeviceProperties, sparse_properties), 800);
    assert_eq!(
        (
            size_of::<DebugUtilsMessengerCreateInfoEXT>(),
            align_of::<DebugUtilsMessengerCreateInfoEXT>()
        ),
        (48, 8)
    );
    assert_eq!(offset_of!(DebugUtilsMessengerCreateInfoEXT, flags), 16);
    assert_eq!(
        offset_of!(DebugUtilsMessengerCreateInfoEXT, message_severity),
        20
    );
    assert_eq!(
        offset_of!(DebugUtilsMessengerCreateInfoEXT, message_type),
        24
    );
    assert_eq!(
        offset_of!(DebugUtilsMessengerCreateInfoEXT, pfn_user_callback),
        32
    );
    assert_eq!(
        offset_of!(DebugUtilsMessengerCreateInfoEXT, p_user_data),
        40
    );
    assert_eq!(
        (
            size_of::<DebugUtilsMessengerCallbackDataEXT>(),
            align_of::<DebugUtilsMessengerCallbackDataEXT>()
        ),
        (96, 8)
    );
    assert_eq!(
        offset_of!(DebugUtilsMessengerCallbackDataEXT, p_message_id_name),
        24
    );
    assert_eq!(
        offset_of!(DebugUtilsMessengerCallbackDataEXT, message_id_number),
        32
    );
    assert_eq!(
        offset_of!(DebugUtilsMessengerCallbackDataEXT, p_message),
        40
    );
    assert_eq!(
        offset_of!(DebugUtilsMessengerCallbackDataEXT, object_count),
        80
    );
    assert_eq!(
        offset_of!(DebugUtilsMessengerCallbackDataEXT, p_objects),
        88
    );
    assert_eq!(
        (
            size_of::<PhysicalDeviceProperties2>(),
            align_of::<PhysicalDeviceProperties2>()
        ),
        (840, 8)
    );
    assert_eq!(offset_of!(PhysicalDeviceProperties2, properties), 16);
    assert_eq!(
        (
            size_of::<PhysicalDeviceDrmPropertiesEXT>(),
            align_of::<PhysicalDeviceDrmPropertiesEXT>()
        ),
        (56, 8)
    );
    assert_eq!(offset_of!(PhysicalDeviceDrmPropertiesEXT, has_render), 20);
    assert_eq!(
        offset_of!(PhysicalDeviceDrmPropertiesEXT, primary_major),
        24
    );
    assert_eq!(offset_of!(PhysicalDeviceDrmPropertiesEXT, render_major), 40);
    assert_eq!(offset_of!(PhysicalDeviceDrmPropertiesEXT, render_minor), 48);
    assert_eq!(
        (
            size_of::<PhysicalDeviceFeatures2>(),
            align_of::<PhysicalDeviceFeatures2>()
        ),
        (240, 8)
    );
    assert_eq!(offset_of!(PhysicalDeviceFeatures2, features), 16);
    assert_eq!(
        (
            size_of::<PhysicalDeviceSynchronization2Features>(),
            align_of::<PhysicalDeviceSynchronization2Features>()
        ),
        (24, 8)
    );
    assert_eq!(
        offset_of!(PhysicalDeviceSynchronization2Features, synchronization2),
        16
    );
    assert_eq!(
        (
            size_of::<QueueFamilyProperties>(),
            align_of::<QueueFamilyProperties>()
        ),
        (24, 4)
    );
    assert_eq!(offset_of!(QueueFamilyProperties, queue_count), 4);
    assert_eq!(
        offset_of!(QueueFamilyProperties, min_image_transfer_granularity),
        12
    );
    assert_eq!(
        (
            size_of::<QueueFamilyProperties2>(),
            align_of::<QueueFamilyProperties2>()
        ),
        (40, 8)
    );
    assert_eq!(
        offset_of!(QueueFamilyProperties2, queue_family_properties),
        16
    );
    assert_eq!(
        (
            size_of::<QueueFamilyGlobalPriorityProperties>(),
            align_of::<QueueFamilyGlobalPriorityProperties>()
        ),
        (88, 8)
    );
    assert_eq!(
        offset_of!(QueueFamilyGlobalPriorityProperties, priority_count),
        16
    );
    assert_eq!(
        offset_of!(QueueFamilyGlobalPriorityProperties, priorities),
        20
    );
    assert_eq!((size_of::<MemoryType>(), align_of::<MemoryType>()), (8, 4));
    assert_eq!((size_of::<MemoryHeap>(), align_of::<MemoryHeap>()), (16, 8));
    assert_eq!(
        (
            size_of::<PhysicalDeviceMemoryProperties>(),
            align_of::<PhysicalDeviceMemoryProperties>()
        ),
        (520, 8)
    );
    assert_eq!(
        offset_of!(PhysicalDeviceMemoryProperties, memory_heap_count),
        260
    );
    assert_eq!(
        offset_of!(PhysicalDeviceMemoryProperties, memory_heaps),
        264
    );
    assert_eq!(
        (
            size_of::<DeviceQueueCreateInfo>(),
            align_of::<DeviceQueueCreateInfo>()
        ),
        (40, 8)
    );
    assert_eq!(offset_of!(DeviceQueueCreateInfo, queue_family_index), 20);
    assert_eq!(offset_of!(DeviceQueueCreateInfo, queue_priorities), 32);
    assert_eq!(
        (
            size_of::<DeviceQueueGlobalPriorityCreateInfo>(),
            align_of::<DeviceQueueGlobalPriorityCreateInfo>()
        ),
        (24, 8)
    );
    assert_eq!(
        offset_of!(DeviceQueueGlobalPriorityCreateInfo, global_priority),
        16
    );
    assert_eq!(
        (
            size_of::<DeviceCreateInfo>(),
            align_of::<DeviceCreateInfo>()
        ),
        (72, 8)
    );
    assert_eq!(offset_of!(DeviceCreateInfo, queue_create_infos), 24);
    assert_eq!(offset_of!(DeviceCreateInfo, enabled_extension_names), 56);
    assert_eq!(offset_of!(DeviceCreateInfo, enabled_features), 64);
    assert_eq!(
        (
            size_of::<BufferCreateInfo>(),
            align_of::<BufferCreateInfo>()
        ),
        (56, 8)
    );
    assert_eq!(offset_of!(BufferCreateInfo, size), 24);
    assert_eq!(offset_of!(BufferCreateInfo, usage), 32);
    assert_eq!(offset_of!(BufferCreateInfo, queue_family_indices), 48);
    assert_eq!(
        (
            size_of::<MemoryRequirements>(),
            align_of::<MemoryRequirements>()
        ),
        (24, 8)
    );
    assert_eq!(offset_of!(MemoryRequirements, memory_type_bits), 16);
    assert_eq!(
        (
            size_of::<MemoryAllocateInfo>(),
            align_of::<MemoryAllocateInfo>()
        ),
        (32, 8)
    );
    assert_eq!(offset_of!(MemoryAllocateInfo, memory_type_index), 24);
    assert_eq!(
        (
            size_of::<ShaderModuleCreateInfo>(),
            align_of::<ShaderModuleCreateInfo>()
        ),
        (40, 8)
    );
    assert_eq!(offset_of!(ShaderModuleCreateInfo, code_size), 24);
    assert_eq!(offset_of!(ShaderModuleCreateInfo, code), 32);
    assert_eq!(
        (
            size_of::<DescriptorSetLayoutBinding>(),
            align_of::<DescriptorSetLayoutBinding>()
        ),
        (24, 8)
    );
    assert_eq!(offset_of!(DescriptorSetLayoutBinding, stage_flags), 12);
    assert_eq!(
        offset_of!(DescriptorSetLayoutBinding, immutable_samplers),
        16
    );
    assert_eq!(
        (
            size_of::<DescriptorSetLayoutCreateInfo>(),
            align_of::<DescriptorSetLayoutCreateInfo>()
        ),
        (32, 8)
    );
    assert_eq!(offset_of!(DescriptorSetLayoutCreateInfo, bindings), 24);
    assert_eq!(
        (
            size_of::<PushConstantRange>(),
            align_of::<PushConstantRange>()
        ),
        (12, 4)
    );
    assert_eq!(offset_of!(PushConstantRange, size), 8);
    assert_eq!(
        (
            size_of::<PipelineLayoutCreateInfo>(),
            align_of::<PipelineLayoutCreateInfo>()
        ),
        (48, 8)
    );
    assert_eq!(offset_of!(PipelineLayoutCreateInfo, set_layouts), 24);
    assert_eq!(
        offset_of!(PipelineLayoutCreateInfo, push_constant_ranges),
        40
    );
    assert_eq!(
        (
            size_of::<PipelineShaderStageCreateInfo>(),
            align_of::<PipelineShaderStageCreateInfo>()
        ),
        (48, 8)
    );
    assert_eq!(offset_of!(PipelineShaderStageCreateInfo, module), 24);
    assert_eq!(offset_of!(PipelineShaderStageCreateInfo, name), 32);
    assert_eq!(
        offset_of!(PipelineShaderStageCreateInfo, specialization_info),
        40
    );
    assert_eq!(
        (
            size_of::<ComputePipelineCreateInfo>(),
            align_of::<ComputePipelineCreateInfo>()
        ),
        (96, 8)
    );
    assert_eq!(offset_of!(ComputePipelineCreateInfo, stage), 24);
    assert_eq!(offset_of!(ComputePipelineCreateInfo, layout), 72);
    assert_eq!(
        offset_of!(ComputePipelineCreateInfo, base_pipeline_index),
        88
    );
    assert_eq!(
        (
            size_of::<DescriptorPoolSize>(),
            align_of::<DescriptorPoolSize>()
        ),
        (8, 4)
    );
    assert_eq!(
        (
            size_of::<DescriptorPoolCreateInfo>(),
            align_of::<DescriptorPoolCreateInfo>()
        ),
        (40, 8)
    );
    assert_eq!(offset_of!(DescriptorPoolCreateInfo, max_sets), 20);
    assert_eq!(offset_of!(DescriptorPoolCreateInfo, pool_sizes), 32);
    assert_eq!(
        (
            size_of::<DescriptorSetAllocateInfo>(),
            align_of::<DescriptorSetAllocateInfo>()
        ),
        (40, 8)
    );
    assert_eq!(offset_of!(DescriptorSetAllocateInfo, descriptor_pool), 16);
    assert_eq!(offset_of!(DescriptorSetAllocateInfo, set_layouts), 32);
    assert_eq!(
        (
            size_of::<DescriptorBufferInfo>(),
            align_of::<DescriptorBufferInfo>()
        ),
        (24, 8)
    );
    assert_eq!(offset_of!(DescriptorBufferInfo, range), 16);
    assert_eq!(
        (
            size_of::<WriteDescriptorSet>(),
            align_of::<WriteDescriptorSet>()
        ),
        (64, 8)
    );
    assert_eq!(offset_of!(WriteDescriptorSet, dst_set), 16);
    assert_eq!(offset_of!(WriteDescriptorSet, descriptor_type), 36);
    assert_eq!(offset_of!(WriteDescriptorSet, buffer_info), 48);
    assert_eq!(offset_of!(WriteDescriptorSet, texel_buffer_view), 56);
    assert_eq!(
        (
            size_of::<CommandPoolCreateInfo>(),
            align_of::<CommandPoolCreateInfo>()
        ),
        (24, 8)
    );
    assert_eq!(offset_of!(CommandPoolCreateInfo, queue_family_index), 20);
    assert_eq!(
        (
            size_of::<CommandBufferAllocateInfo>(),
            align_of::<CommandBufferAllocateInfo>()
        ),
        (32, 8)
    );
    assert_eq!(offset_of!(CommandBufferAllocateInfo, level), 24);
    assert_eq!(
        offset_of!(CommandBufferAllocateInfo, command_buffer_count),
        28
    );
    assert_eq!(
        (
            size_of::<CommandBufferBeginInfo>(),
            align_of::<CommandBufferBeginInfo>()
        ),
        (32, 8)
    );
    assert_eq!(offset_of!(CommandBufferBeginInfo, inheritance_info), 24);
    assert_eq!((size_of::<BufferCopy>(), align_of::<BufferCopy>()), (24, 8));
    assert_eq!(offset_of!(BufferCopy, size), 16);
    assert_eq!(
        (size_of::<MemoryBarrier2>(), align_of::<MemoryBarrier2>()),
        (48, 8)
    );
    assert_eq!(offset_of!(MemoryBarrier2, src_stage_mask), 16);
    assert_eq!(offset_of!(MemoryBarrier2, dst_access_mask), 40);
    assert_eq!(
        (size_of::<DependencyInfo>(), align_of::<DependencyInfo>()),
        (64, 8)
    );
    assert_eq!(offset_of!(DependencyInfo, memory_barrier_count), 20);
    assert_eq!(offset_of!(DependencyInfo, memory_barriers), 24);
    assert_eq!(offset_of!(DependencyInfo, image_memory_barriers), 56);
    assert_eq!(
        (size_of::<FenceCreateInfo>(), align_of::<FenceCreateInfo>()),
        (24, 8)
    );
    assert_eq!(
        (
            size_of::<CommandBufferSubmitInfo>(),
            align_of::<CommandBufferSubmitInfo>()
        ),
        (32, 8)
    );
    assert_eq!(offset_of!(CommandBufferSubmitInfo, command_buffer), 16);
    assert_eq!(offset_of!(CommandBufferSubmitInfo, device_mask), 24);
    assert_eq!(
        (size_of::<SubmitInfo2>(), align_of::<SubmitInfo2>()),
        (64, 8)
    );
    assert_eq!(offset_of!(SubmitInfo2, wait_semaphore_info_count), 20);
    assert_eq!(offset_of!(SubmitInfo2, command_buffer_infos), 40);
    assert_eq!(offset_of!(SubmitInfo2, signal_semaphore_infos), 56);
}

#[test]
fn enumerants_match_vulkan_core_h() {
    assert_eq!((SUCCESS, TIMEOUT, ERROR_DEVICE_LOST), (0, 2, -4));
    assert_eq!((FALSE, TRUE, PHYSICAL_DEVICE_TYPE_CPU), (0, 1, 4));
    assert_eq!(
        (
            DEBUG_UTILS_MESSAGE_SEVERITY_WARNING,
            DEBUG_UTILS_MESSAGE_SEVERITY_ERROR,
            DEBUG_UTILS_MESSAGE_TYPE_GENERAL,
            DEBUG_UTILS_MESSAGE_TYPE_VALIDATION,
        ),
        (0x100, 0x1000, 0x1, 0x2)
    );
    assert_eq!(QUEUE_GLOBAL_PRIORITY_LOW, 128);
    assert_eq!(
        [
            PIPELINE_STAGE_2_COMPUTE_SHADER,
            PIPELINE_STAGE_2_HOST,
            PIPELINE_STAGE_2_ALL_TRANSFER,
            ACCESS_2_TRANSFER_READ,
            ACCESS_2_TRANSFER_WRITE,
            ACCESS_2_HOST_READ,
            ACCESS_2_SHADER_STORAGE_READ,
            ACCESS_2_SHADER_STORAGE_WRITE,
        ],
        [
            2048,
            16384,
            4096,
            2048,
            4096,
            8192,
            8_589_934_592,
            17_179_869_184
        ]
    );
    assert_eq!(
        [
            PhysicalDeviceFeatures2::default().s_type,
            QueueFamilyProperties2::default().s_type,
            DebugUtilsMessengerCreateInfoEXT::default().s_type,
            DeviceQueueGlobalPriorityCreateInfo::default().s_type,
            QueueFamilyGlobalPriorityProperties::default().s_type,
            MemoryBarrier2::default().s_type,
            DependencyInfo::default().s_type,
            SubmitInfo2::default().s_type,
            CommandBufferSubmitInfo::default().s_type,
            PhysicalDeviceSynchronization2Features::default().s_type,
            PhysicalDeviceDrmPropertiesEXT::default().s_type,
        ],
        [
            1_000_059_000,
            1_000_059_005,
            1_000_128_004,
            1_000_174_000,
            1_000_388_001,
            1_000_314_000,
            1_000_314_003,
            1_000_314_004,
            1_000_314_006,
            1_000_314_007,
            1_000_353_000
        ]
    );
}

/// The child process of `the_watchdog_aborts_a_call_past_its_deadline`:
/// with `FAETYPE_TEST_WATCHDOG` set, it makes itself undumpable, so its
/// abort leaves no core dump; returns from a call guarded for 100 ms
/// within one guarded for 1 s, then outlives the inner limit within the
/// outer call and the outer limit unguarded; prints `in time`; and then
/// sleeps for 10 s in a call guarded for 100 ms. Without the variable, it
/// does nothing.
#[test]
fn watchdog_process() {
    if std::env::var_os("FAETYPE_TEST_WATCHDOG").is_none() {
        return;
    }
    unsafe extern "C" {
        fn prctl(option: std::ffi::c_int, ...) -> std::ffi::c_int;
    }
    /// `PR_SET_DUMPABLE` from `<linux/prctl.h>`.
    const PR_SET_DUMPABLE: std::ffi::c_int = 4;
    // SAFETY: PR_SET_DUMPABLE takes one integer argument and changes only
    // whether the process may dump core.
    assert_eq!(unsafe { prctl(PR_SET_DUMPABLE, 0 as std::ffi::c_ulong) }, 0);
    let watchdog = Watchdog::start();
    let limit = Duration::from_millis(100);
    watchdog.guard("an outer call", 10 * limit, || {
        watchdog.guard("an inner call", limit, || ());
        std::thread::sleep(3 * limit);
    });
    std::thread::sleep(12 * limit);
    eprintln!("in time");
    watchdog.guard("a sleeping call", limit, || {
        std::thread::sleep(Duration::from_secs(10))
    });
    eprintln!("past the deadline");
}

#[test]
fn the_watchdog_aborts_a_call_past_its_deadline() {
    let start = Instant::now();
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "raster::edges::gpu::tests::vulkan::tests::watchdog_process",
        ])
        .args(["--test-threads=1", "--nocapture"])
        .env("FAETYPE_TEST_WATCHDOG", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.signal(), Some(6), "{stderr}");
    assert!(start.elapsed() < Duration::from_secs(8));
    assert!(stderr.contains("in time\n"), "{stderr}");
    assert!(
        stderr.contains("gpu watchdog: a sleeping call passed its deadline: aborting the process"),
        "{stderr}"
    );
    assert!(!stderr.contains("past the deadline"), "{stderr}");
}

#[test]
fn open_cpu_reports_missing_lavapipe_without_touching_hardware() {
    if !icd::cpu_manifests().is_empty() {
        return;
    }
    for validate in [false, true] {
        let error = match Gpu::open_cpu(validate) {
            Ok(gpu) => panic!("unexpected CPU device opened: {}", gpu.name),
            Err(error) => error,
        };
        assert!(error.contains("vulkan-swrast"), "{error}");
        assert!(error.contains("lvp_icd"), "{error}");
    }
}

#[test]
fn validation_callback_handles_messages_nulls_and_poisoned_mutex() {
    let validation = Validation::new();
    let user_data = validation.state.cast();
    let empty_data = DebugUtilsMessengerCallbackDataEXT {
        s_type: 0,
        p_next: std::ptr::null(),
        flags: 0,
        p_message_id_name: std::ptr::null(),
        message_id_number: 0,
        p_message: std::ptr::null(),
        queue_label_count: 0,
        p_queue_labels: std::ptr::null(),
        cmd_buf_label_count: 0,
        p_cmd_buf_labels: std::ptr::null(),
        object_count: 0,
        p_objects: std::ptr::null(),
    };
    let warning = DebugUtilsMessengerCallbackDataEXT {
        p_message: c"harmless warning".as_ptr(),
        ..empty_data
    };
    let non_utf8 = b"bad \xff utf8\0";
    let error = DebugUtilsMessengerCallbackDataEXT {
        p_message: non_utf8.as_ptr().cast(),
        ..empty_data
    };

    // SAFETY: every pointer passed here is either null (which the callback
    // handles) or points to a live stack/owned value for the call's duration.
    unsafe {
        assert_eq!(
            validation_callback(
                DEBUG_UTILS_MESSAGE_SEVERITY_WARNING,
                DEBUG_UTILS_MESSAGE_TYPE_VALIDATION,
                &warning,
                user_data,
            ),
            FALSE
        );
        assert_eq!(
            validation_callback(
                DEBUG_UTILS_MESSAGE_SEVERITY_ERROR,
                DEBUG_UTILS_MESSAGE_TYPE_VALIDATION,
                &error,
                user_data,
            ),
            FALSE
        );
        assert_eq!(
            validation_callback(
                DEBUG_UTILS_MESSAGE_SEVERITY_ERROR,
                DEBUG_UTILS_MESSAGE_TYPE_VALIDATION,
                &empty_data,
                user_data,
            ),
            FALSE
        );
        assert_eq!(
            validation_callback(
                DEBUG_UTILS_MESSAGE_SEVERITY_ERROR,
                DEBUG_UTILS_MESSAGE_TYPE_GENERAL,
                std::ptr::null(),
                user_data,
            ),
            FALSE
        );
        assert_eq!(
            validation_callback(
                DEBUG_UTILS_MESSAGE_SEVERITY_ERROR,
                DEBUG_UTILS_MESSAGE_TYPE_GENERAL,
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
            FALSE
        );
    }

    assert_eq!(
        validation.take_errors(),
        vec![
            "bad \u{fffd} utf8".to_string(),
            "<null message>".to_string(),
            "<null callback data>".to_string(),
        ]
    );

    // Poison `ValidationState::errors` and verify the callback and
    // `take_errors` both recover without panicking.
    let state_ptr = validation.state;
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `state_ptr` is owned by `validation` for this test.
        let state: &ValidationState = unsafe { &*state_ptr };
        let _guard = state.errors.lock().unwrap();
        panic!("poison mutex");
    }));
    let after_poison = DebugUtilsMessengerCallbackDataEXT {
        p_message: c"after poison".as_ptr(),
        ..empty_data
    };
    // SAFETY: `after_poison` and `user_data` are live for this call.
    unsafe {
        assert_eq!(
            validation_callback(
                DEBUG_UTILS_MESSAGE_SEVERITY_ERROR,
                DEBUG_UTILS_MESSAGE_TYPE_VALIDATION,
                &after_poison,
                user_data,
            ),
            FALSE
        );
    }
    assert_eq!(validation.take_errors(), vec!["after poison".to_string()]);
}

#[test]
fn parses_proc_status_thread_count() {
    assert_eq!(
        parse_thread_count("Name:\tfaetype\nThreads:\t2\nSigQ:\t0/123\n"),
        Some(2)
    );
    assert_eq!(parse_thread_count("Threads: 1\n"), Some(1));
    assert_eq!(parse_thread_count("Name:\tfaetype\n"), None);
    assert_eq!(parse_thread_count("Threads:\tabc\n"), None);
}
