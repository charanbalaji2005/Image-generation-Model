/// On-device image generation for ACIGE Studio (Android).
///
/// Runs the mobile model pack built by `server/scripts/build_mobile_pack.py`: Stable Diffusion
/// 1.5 with LCM-LoRA fused in (4 steps, no guidance pass), int8 UNet and text encoder, TAESD
/// decoder/encoder, on ONNX Runtime's CPU provider.
library;

import 'dart:async';
import 'dart:io' show Platform;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'src/clip_tokenizer.dart';

export 'src/clip_tokenizer.dart';

/// Thrown by [OnDeviceEngine.generate]. [code] is `cancelled`, `out_of_memory`, `failed` or
/// `unsupported`.
class OnDeviceException implements Exception {
  OnDeviceException(this.code, this.message);

  final String code;
  final String message;

  bool get cancelled => code == 'cancelled';

  @override
  String toString() => message;
}

/// What [OnDeviceEngine.status] reports about the model pack and detected phone hardware.
class OnDeviceStatus {
  OnDeviceStatus(this.raw);

  final Map<String, dynamic> raw;

  bool get installed => raw['installed'] == true;
  bool get loaded => raw['loaded'] == true;
  String get name => raw['name'] as String? ?? 'SD 1.5 LCM (mobile)';
  int get sizeBytes => (raw['size_bytes'] as num?)?.toInt() ?? 0;

  // Memory (RAM)
  int get ramTotalMb => (raw['ram_total_mb'] as num?)?.toInt() ?? 0;
  int get ramAvailableMb => (raw['ram_available_mb'] as num?)?.toInt() ?? 0;
  int get ramThresholdMb => (raw['ram_threshold_mb'] as num?)?.toInt() ?? 0;
  bool get ramSufficient => raw['ram_sufficient'] as bool? ?? (ramTotalMb == 0 || ramTotalMb >= 5500);
  bool get lowMemory => raw['low_memory'] == true;

  // Processor (CPU / SoC)
  int get threads => (raw['threads'] as num?)?.toInt() ?? 0;
  int get cpuCores => (raw['cpu_cores'] as num?)?.toInt() ?? 0;
  int get cpuMaxMhz => (raw['cpu_max_mhz'] as num?)?.toInt() ?? 0;
  String get cpuSoc => raw['cpu_soc'] as String? ?? '';
  String get cpuHardware => raw['cpu_hardware'] as String? ?? '';
  List<String> get cpuFeatures => _stringList(raw['cpu_features']);
  String get device => raw['device'] as String? ?? '';
  String get abi => raw['abi'] as String? ?? '';
  List<String> get supportedAbis => _stringList(raw['supported_abis']);

  // Graphics (GPU / Vulkan / OpenGL ES)
  String get gpuName => raw['gpu_name'] as String? ?? '';
  String get gpuVendor => raw['gpu_vendor'] as String? ?? '';
  String get gpuType => raw['gpu_type'] as String? ?? '';
  int get gpuVramMb => (raw['gpu_vram_mb'] as num?)?.toInt() ?? 0;
  bool get gpuCompute => raw['gpu_compute'] == true;
  bool get vulkanSupported => raw['vulkan_supported'] == true;
  String get vulkanVersion => raw['vulkan_version'] as String? ?? '';
  String get glesRenderer => raw['gles_renderer'] as String? ?? '';
  String get glesVendor => raw['gles_vendor'] as String? ?? '';
  String get glesVersion => raw['gles_version'] as String? ?? '';

  // Neural accelerator (NPU / NNAPI / ONNX Runtime providers)
  bool get npuAvailable => raw['npu_available'] == true;
  List<String> get npuDevices => _stringList(raw['npu_devices']);
  bool get nnapiAvailable => raw['nnapi_available'] == true;
  bool get nnapiProviderUsable => raw['nnapi_provider_usable'] == true;
  List<Map<String, dynamic>> get nnapiDevices => (raw['nnapi_devices'] as List? ?? const [])
      .whereType<Map>()
      .map((e) => Map<String, dynamic>.from(e))
      .toList(growable: false);
  List<String> get availableProviders => _stringList(raw['available_providers']);

  // Compute execution backend
  String get preferredBackend => raw['preferred_backend'] as String? ?? 'auto';
  String? get loadedBackend => raw['loaded_backend'] as String?;
  String get backendSummary => raw['backend_summary'] as String? ?? '';
  Map<String, String> get providersActive => (raw['providers_active'] as Map? ?? const {})
      .map((k, v) => MapEntry('$k', '$v'));

  String? get source => raw['source'] as String?;
  String get packDir => raw['pack_dir'] as String? ?? '';
  double? get loadSeconds => (raw['load_seconds'] as num?)?.toDouble();

  /// Concise hardware description strings shared across Settings and Create.
  String get cpuSummary {
    final model = cpuSoc.isNotEmpty ? cpuSoc : (abi.isNotEmpty ? abi : 'CPU');
    final cores = cpuCores > 0 ? '$threads/$cpuCores cores' : '$threads threads';
    final ghz = cpuMaxMhz > 0 ? '${(cpuMaxMhz / 1000.0).toStringAsFixed(2)} GHz' : '';
    final isa = cpuFeatures.take(4).join(' · ');
    return [model, cores, if (ghz.isNotEmpty) ghz, if (isa.isNotEmpty) isa].join('  ·  ');
  }

  String get gpuSummary {
    final name = gpuName.isNotEmpty ? gpuName : 'Not detected';
    final api = vulkanSupported && vulkanVersion.isNotEmpty
        ? 'Vulkan $vulkanVersion${gpuCompute ? ' (compute)' : ''}'
        : (glesRenderer.isNotEmpty ? 'OpenGL ES' : '');
    return [name, if (api.isNotEmpty) api].join('  ·  ');
  }

  String get npuSummary {
    if (npuAvailable && npuDevices.isNotEmpty) {
      return '${npuDevices.join(', ')} (NNAPI)';
    }
    if (nnapiProviderUsable) return 'NNAPI hardware accelerator';
    if (nnapiAvailable) return 'No dedicated NPU (NNAPI CPU/GPU)';
    return 'Not detected';
  }

  String get ramSummary {
    if (ramTotalMb <= 0) return 'Unknown RAM';
    final freeGb = (ramAvailableMb / 1024).toStringAsFixed(1);
    final totalGb = (ramTotalMb / 1024).toStringAsFixed(1);
    return '$freeGb / $totalGb GB free';
  }

  static List<String> _stringList(Object? v) =>
      (v as List? ?? const []).map((e) => '$e').where((s) => s.isNotEmpty).toList(growable: false);
}

/// One generated image.
class OnDeviceResult {
  OnDeviceResult(this.raw);

  final Map<String, dynamic> raw;

  Uint8List get png => raw['png'] as Uint8List;
  int get width => (raw['width'] as num).toInt();
  int get height => (raw['height'] as num).toInt();
  int get seed => (raw['seed'] as num).toInt();
  int get steps => (raw['steps'] as num).toInt();
  Map<String, dynamic> get timings => Map<String, dynamic>.from(raw['timings'] as Map? ?? const {});
}

class OnDeviceEngine {
  OnDeviceEngine._();

  static final OnDeviceEngine instance = OnDeviceEngine._();

  static const _method = MethodChannel('acige_ondevice');
  static const _events = EventChannel('acige_ondevice/progress');

  /// The native engine exists on Android only.
  static bool get supported => !kIsWeb && Platform.isAndroid;

  /// Recommended sizes: multiples of 64 px around 512x512 (the model's native area).
  static const sizes = <String, (int, int)>{
    '1:1': (512, 512),
    '16:9': (640, 384),
    '9:16': (384, 640),
    '4:3': (576, 448),
    '3:4': (448, 576),
    '3:2': (576, 384),
    '2:3': (384, 576),
    '21:9': (704, 320),
  };

  Stream<Map<String, dynamic>>? _progress;
  ClipTokenizer? _tokenizer;

  /// Stage/step events while [generate] runs (same shapes as the ACIGE server's job events).
  Stream<Map<String, dynamic>> get progress =>
      _progress ??= _events.receiveBroadcastStream().map((e) => Map<String, dynamic>.from(e as Map));

  Future<ClipTokenizer> tokenizer() async {
    return _tokenizer ??= ClipTokenizer.fromFiles(
      await rootBundle.loadString('packages/acige_ondevice/assets/clip/vocab.json'),
      await rootBundle.loadString('packages/acige_ondevice/assets/clip/merges.txt'),
    );
  }

  Future<OnDeviceStatus> status({String backend = 'auto'}) async {
    if (!supported) return OnDeviceStatus(const {'installed': false});
    final r = await _method.invokeMethod<Map>('status', {'backend': backend});
    return OnDeviceStatus(Map<String, dynamic>.from(r ?? const {}));
  }

  /// Loads the model into memory ahead of the first generation (otherwise [generate] does it).
  Future<OnDeviceStatus> load({String backend = 'auto'}) async {
    final r = await _call<Map>('load', {'encoder': false, 'backend': backend});
    return OnDeviceStatus(Map<String, dynamic>.from(r ?? const {}));
  }

  Future<OnDeviceResult> generate({
    required String prompt,
    required int seed,
    int width = 512,
    int height = 512,
    int steps = 4,
    Uint8List? initImage,
    double strength = 0.6,
    bool preview = true,
    String backend = 'auto',
  }) async {
    final tokens = (await tokenizer()).encode(prompt);
    final r = await _call<Map>('generate', {
      'tokens': tokens,
      'seed': seed,
      'width': width,
      'height': height,
      'steps': steps,
      'init_image': initImage,
      'strength': strength,
      'preview': preview,
      'backend': backend,
    });
    return OnDeviceResult(Map<String, dynamic>.from(r!));
  }

  Future<void> cancel() async {
    if (supported) await _method.invokeMethod<void>('cancel');
  }

  /// Frees the ~1.2 GB the loaded model holds.
  Future<void> unload() async {
    if (supported) await _call<void>('unload');
  }

  Future<T?> _call<T>(String method, [Object? args]) async {
    if (!supported) throw OnDeviceException('unsupported', 'On-device generation is available on Android only.');
    try {
      return await _method.invokeMethod<T>(method, args);
    } on PlatformException catch (e) {
      throw OnDeviceException(e.code, e.message ?? e.code);
    }
  }
}
