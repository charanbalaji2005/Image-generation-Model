import 'package:acige_ondevice/acige_ondevice.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('OnDeviceStatus parses RAM, CPU, GPU, NPU and backend telemetry', () {
    final s = OnDeviceStatus({
      'installed': true,
      'loaded': true,
      'name': 'SD 1.5 LCM (mobile int8)',
      'size_bytes': 1111716456,
      'ram_total_mb': 8192,
      'ram_available_mb': 5120,
      'ram_sufficient': true,
      'low_memory': false,
      'threads': 4,
      'cpu_cores': 8,
      'cpu_max_mhz': 3200,
      'cpu_soc': 'Qualcomm SM8550-AB',
      'cpu_features': ['NEON', 'FP16', 'DotProd', 'I8MM'],
      'abi': 'arm64-v8a',
      'device': 'Xiaomi 2304FPN6DC',
      'gpu_name': 'Adreno (TM) 740',
      'gpu_vendor': 'Qualcomm',
      'gpu_type': 'integrated',
      'gpu_compute': true,
      'vulkan_supported': true,
      'vulkan_version': '1.3.128',
      'npu_available': true,
      'npu_devices': ['qti-htp'],
      'nnapi_available': true,
      'nnapi_provider_usable': true,
      'available_providers': ['CPU', 'NNAPI'],
      'preferred_backend': 'auto',
      'backend_summary': 'CPU (NEON/FP16/DotProd) UNet · NNAPI VAE',
      'providers_active': {'unet': 'CPU', 'text_encoder': 'CPU', 'decoder': 'NNAPI'},
    });

    expect(s.installed, isTrue);
    expect(s.ramSufficient, isTrue);
    expect(s.ramSummary, '5.0 / 8.0 GB free');
    expect(s.cpuSummary, contains('Qualcomm SM8550-AB'));
    expect(s.cpuSummary, contains('4/8 cores'));
    expect(s.cpuSummary, contains('3.20 GHz'));
    expect(s.cpuSummary, contains('DotProd'));
    expect(s.gpuSummary, 'Adreno (TM) 740  ·  Vulkan 1.3.128 (compute)');
    expect(s.npuSummary, 'qti-htp (NNAPI)');
    expect(s.providersActive['decoder'], 'NNAPI');
  });

  test('OnDeviceStatus handles minimal / fallback hardware fields cleanly', () {
    final s = OnDeviceStatus({
      'installed': false,
      'ram_total_mb': 4096,
      'ram_available_mb': 2048,
      'threads': 4,
      'abi': 'arm64-v8a',
      'gles_renderer': 'Mali-G57 MC2',
    });

    expect(s.ramSufficient, isFalse);
    expect(s.cpuSummary, 'arm64-v8a  ·  4 threads');
    expect(s.gpuSummary, 'Not detected  ·  OpenGL ES');
    expect(s.npuSummary, 'Not detected');
    expect(s.preferredBackend, 'auto');
  });
}
