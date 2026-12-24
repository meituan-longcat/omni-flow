use omni_flow_data_flow_v2::{
    memory::ExternalTensorWrite, tmp_param::TensorSpec, weight_share::Dtype,
};
use omni_native_runtime::task::block_on;

#[test]
fn restore_transposed_padded_slot_preserves_siblings_and_rejects_short_source() {
    block_on(async {
        let mut storage = [99u8; 32];
        let spec = TensorSpec {
            dtype: Dtype::U8,
            shape: vec![3, 2],
            strides: vec![1, 8],
            offset: 4,
        };
        let mut writer =
            unsafe { ExternalTensorWrite::new(storage.as_mut_ptr() as u64, spec, None) }.unwrap();
        assert!(unsafe { writer.copy_from_host(&[1, 2]).await }.is_err());
        assert_eq!(storage, [99; 32]);
        unsafe {
            writer.copy_from_host(&[1, 2, 3, 4, 5, 6]).await.unwrap();
        }
        assert!(writer.physical_joined());
        let mut expected = [99u8; 32];
        for (index, value) in [(4, 1), (12, 2), (5, 3), (13, 4), (6, 5), (14, 6)] {
            expected[index] = value;
        }
        assert_eq!(storage, expected);
    });
}

#[test]
fn restore_rejects_overlapping_destinations_but_accepts_empty_and_singleton_axes() {
    let mut storage = [0u8; 16];
    for strides in [vec![0, 1], vec![1, 1], vec![2, 2]] {
        assert!(unsafe {
            ExternalTensorWrite::new(
                storage.as_mut_ptr() as u64,
                TensorSpec {
                    dtype: Dtype::U8,
                    shape: vec![2, 3],
                    strides,
                    offset: 0,
                },
                None,
            )
        }
        .is_err());
    }
    for (shape, strides) in [(vec![0, 3], vec![0, 0]), (vec![1, 3], vec![0, 1])] {
        let mut writer = unsafe {
            ExternalTensorWrite::new(
                storage.as_mut_ptr() as u64,
                TensorSpec {
                    dtype: Dtype::U8,
                    shape: shape.clone(),
                    strides,
                    offset: 0,
                },
                None,
            )
        }
        .unwrap();
        block_on(async {
            unsafe {
                writer
                    .copy_from_host(&vec![7; shape.iter().product()])
                    .await
                    .unwrap();
            }
        });
        assert!(writer.physical_joined());
    }
}

#[cfg(feature = "native-device-tests")]
#[path = "support/cuda_producer.rs"]
mod producer_support;

#[cfg(feature = "native-device-tests")]
#[test]
fn real_cuda_restore_capture_and_immediate_buffer_reuse() {
    use omni_flow_data_flow_v2::{
        global_param::{
            local_transport::LocalTransport,
            replicas::{Location, StorageMedium},
        },
        memory::{ExternalTensorRead, ProducerOutcome, TensorReadPlan},
        Transport,
    };
    let ordinal = std::env::var("OMNI_FLOW_V2_CUDA_DEVICE")
        .expect("explicit CUDA device")
        .parse()
        .unwrap();
    let transport = LocalTransport::default();
    let location = Location {
        endpoint: "local".into(),
        epoch: 1,
        pool: "restore".into(),
        storage: StorageMedium::Device { device: ordinal },
    };
    // Larger than one DMA staging wave, with padding and independent siblings.
    let count = 524291usize;
    transport
        .register_device_location(location.clone(), 1, count * 2 + 32)
        .unwrap();
    let pages = transport
        .allocate_replicas(&location, count * 2 + 32, 1)
        .unwrap();
    let mut grant = transport.prepare_device_write(&pages).unwrap();
    let view = unsafe { grant.views().unwrap()[0].clone() };
    let stream = producer_support::Stream::new(ordinal);
    let spec = TensorSpec {
        dtype: Dtype::U8,
        shape: vec![2, count],
        strides: vec![count + 16, 1],
        offset: 8,
    };
    for value in [17u8, 53, 181] {
        unsafe {
            stream.fill(view.address, 99, view.bytes);
        }
        let mut writer = unsafe {
            ExternalTensorWrite::new(
                view.address,
                spec.clone(),
                Some((ordinal, stream.stream as usize as u64)),
            )
        }
        .unwrap();
        block_on(async {
            // Rejected work must still drain prior compute before returning
            // the destination to another request; validation is not a fence.
            if value == 17 {
                assert!(unsafe { writer.copy_from_host(&[0]).await }.is_err());
                assert!(!writer.physical_joined());
                writer.join_destination().await.unwrap();
                assert!(writer.physical_joined());
            }
            unsafe {
                writer.copy_from_host(&vec![value; count * 2]).await.unwrap();
            }
        });
        assert!(writer.physical_joined());
        let plan = unsafe {
            TensorReadPlan::new(
                view.address,
                TensorSpec::contiguous(Dtype::U8, vec![view.bytes]),
            )
        }
        .unwrap();
        let mut reader = unsafe { ExternalTensorRead::from_ready(plan, Some(ordinal)) }.unwrap();
        let captured = block_on(async { unsafe { reader.read().await.unwrap() } });
        assert!(reader.physical_joined());
        for (index, byte) in captured.into_iter().enumerate() {
            assert_eq!(
                byte,
                if (8..8 + count).contains(&index) || (count + 24..count * 2 + 24).contains(&index) {
                    value
                } else {
                    99
                },
                "byte {index}"
            );
        }
    }
    unsafe {
        grant.record_completion(stream.stream).unwrap();
    }
    assert_eq!(
        producer_support::ready(|| grant.poll()),
        ProducerOutcome::Complete
    );
    drop(grant);
    transport.free_replicas(&pages).unwrap();
}
