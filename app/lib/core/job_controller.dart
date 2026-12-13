import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:acige_ondevice/acige_ondevice.dart';
import 'package:flutter/foundation.dart';

import 'api_client.dart';
import 'gallery_store.dart';

enum JobPhase { idle, submitting, running, done, error, cancelled }

const stageLabels = <String, String>{
  'queued': 'Waiting for the GPU',
  'started': 'Starting',
  'routing': 'Selecting model',
  'loading_model': 'Loading model',
  'encoding_prompt': 'Encoding prompt',
  'denoising': 'Denoising',
  'decoding': 'Generating image',
  'evaluating': 'Evaluating candidates',
  'candidate': 'Evaluating candidates',
  'correcting': 'Correcting selected regions',
  'refining': 'Refining details',
  'recovering': 'Recovering GPU memory',
  'planning': 'Planning edit',
  'saving': 'Saving output',
  'downloading': 'Downloading result',
  'cancelling': 'Cancelling',
};

/// Drives one server job and exposes its *reported* progress. Nothing here is
/// simulated: every value shown comes from a server event or a local clock.
class JobController extends ChangeNotifier {
  JobController(this.api, this.gallery);

  ApiClient api;
  final GalleryStore gallery;

  JobPhase phase = JobPhase.idle;
  String? jobId;
  String stage = '';
  String message = '';
  String? activeModel;
  int step = 0;
  int total = 0;
  double? stageEta;
  double? vramGb;
  Uint8List? preview;
  String? error;
  Map<String, dynamic>? result;
  List<GalleryItem> outputs = [];
  final List<String> log = [];
  DateTime? _started;
  Timer? _ticker;
  StreamSubscription<Map<String, dynamic>>? _sub;
  bool _local = false;

  Duration get elapsed => _started == null ? Duration.zero : DateTime.now().difference(_started!);
  bool get busy => phase == JobPhase.submitting || phase == JobPhase.running;
  String get stageLabel => stageLabels[stage] ?? stage;

  void reset() {
    phase = JobPhase.idle;
    stage = '';
    message = '';
    step = 0;
    total = 0;
    preview = null;
    error = null;
    result = null;
    stageEta = null;
    vramGb = null;
    activeModel = null;
    outputs = [];
    log.clear();
    notifyListeners();
  }

  /// Generates [count] images on this phone (seeds [seed], [seed]+1, ...) and saves them to the
  /// gallery. Progress comes from the native engine's stage/step events.
  Future<List<GalleryItem>> runLocal({
    required String prompt,
    required String fullPrompt,
    required int seed,
    required int width,
    required int height,
    int steps = 4,
    int count = 1,
    Uint8List? initImage,
    double strength = 0.6,
    String backend = 'auto',
  }) async {
    final engine = OnDeviceEngine.instance;
    reset();
    _local = true;
    phase = JobPhase.running;
    stage = 'started';
    activeModel = 'sd15_mobile';
    _started = DateTime.now();
    _ticker = Timer.periodic(const Duration(seconds: 1), (_) => notifyListeners());
    notifyListeners();
    final completer = Completer<List<GalleryItem>>();
    _sub = engine.progress.listen((ev) {
      if (ev['type'] == 'stage' && count > 1) {
        ev = {...ev, 'message': 'Image ${outputs.length + 1} of $count · ${ev['message'] ?? ''}'};
      }
      _onEvent(ev, 'generation', null, prompt, completer);
    });
    final saved = <GalleryItem>[];
    try {
      for (var i = 0; i < count; i++) {
        final r = await engine.generate(
          prompt: fullPrompt,
          seed: seed + i,
          width: width,
          height: height,
          steps: steps,
          initImage: initImage,
          strength: strength,
          backend: backend,
        );
        stage = 'saving';
        notifyListeners();
        saved.add(await gallery.add(
          r.png,
          kind: 'generation',
          prompt: prompt,
          model: 'sd15_mobile',
          seed: r.seed,
          width: r.width,
          height: r.height,
          meta: {
            'engine': 'on-device',
            'model': 'sd15_mobile',
            'prompt': fullPrompt,
            'seed': r.seed,
            'steps': r.steps,
            'width': r.width,
            'height': r.height,
            if (initImage != null) 'reference_strength': strength,
            'timings': r.timings,
            'threads': r.raw['threads'],
            if (r.raw['backend_summary'] != null) 'backend': r.raw['backend_summary'],
            if (r.raw['providers_active'] != null) 'providers_active': r.raw['providers_active'],
            if (r.raw['cpu_soc'] != null) 'cpu_soc': r.raw['cpu_soc'],
            if (r.raw['gpu_name'] != null) 'gpu_name': r.raw['gpu_name'],
            if (r.raw['npu_available'] != null) 'npu_available': r.raw['npu_available'],
          },
        ));
        outputs = List.of(saved);
      }
      _stop(JobPhase.done);
      if (!completer.isCompleted) completer.complete(saved);
    } on OnDeviceException catch (e) {
      if (e.cancelled) {
        outputs = saved;
        _stop(JobPhase.cancelled);
        if (!completer.isCompleted) completer.complete(saved);
      } else {
        _fail(e.message, completer);
      }
    } catch (e) {
      _fail('$e', completer);
    }
    return completer.future;
  }

  /// Submits a job, follows its events, downloads the images into the gallery.
  Future<List<GalleryItem>> run(
    Future<String> Function() submit, {
    required String kind,
    String? parentId,
    String fallbackPrompt = '',
  }) async {
    reset();
    _local = false;
    phase = JobPhase.submitting;
    stage = 'queued';
    _started = DateTime.now();
    _ticker = Timer.periodic(const Duration(seconds: 1), (_) => notifyListeners());
    notifyListeners();
    final completer = Completer<List<GalleryItem>>();
    try {
      jobId = await submit();
      phase = JobPhase.running;
      notifyListeners();
      _sub = api.jobEvents(jobId!).listen(
        (ev) async {
          await _onEvent(ev, kind, parentId, fallbackPrompt, completer);
        },
        onError: (Object e) => _fail(e.toString(), completer),
        onDone: () {
          if (!completer.isCompleted) _fail('Connection to the server was lost.', completer);
        },
      );
    } on ApiException catch (e) {
      _fail(e.message, completer);
    } catch (e) {
      _fail('$e', completer);
    }
    return completer.future;
  }

  Future<void> _onEvent(
    Map<String, dynamic> ev,
    String kind,
    String? parentId,
    String fallbackPrompt,
    Completer<List<GalleryItem>> completer,
  ) async {
    final type = ev['type'] as String? ?? '';
    switch (type) {
      case 'stage':
        stage = ev['stage'] as String? ?? stage;
        message = ev['message'] as String? ?? '';
        if (ev['model'] is String) activeModel = ev['model'] as String;
        if (stage == 'routing' && ev['routing'] is Map) {
          final ranked = (ev['routing'] as Map)['ranked'] as List?;
          if (ranked != null && ranked.isNotEmpty) activeModel = (ranked.first as Map)['model'] as String?;
        }
        step = 0;
        total = 0;
        stageEta = null;
        if (message.isNotEmpty) log.add(message);
      case 'step':
        step = (ev['step'] as num?)?.toInt() ?? step;
        total = (ev['total'] as num?)?.toInt() ?? total;
        stageEta = (ev['stage_eta_s'] as num?)?.toDouble();
        vramGb = (ev['vram_gb'] as num?)?.toDouble() ?? vramGb;
        final p = ev['preview'];
        if (p is String) preview = base64Decode(p);
      case 'queued' || 'started':
        stage = type;
      case 'done':
        await _finish(ev['result'], kind, parentId, fallbackPrompt, completer);
        return;
      case 'error':
        _fail(ev['message'] as String? ?? 'Generation failed', completer);
        return;
      case 'cancelled':
        _stop(JobPhase.cancelled);
        if (!completer.isCompleted) completer.complete(const []);
        return;
    }
    notifyListeners();
  }

  Future<void> _finish(
    dynamic res,
    String kind,
    String? parentId,
    String fallbackPrompt,
    Completer<List<GalleryItem>> completer,
  ) async {
    try {
      stage = 'downloading';
      notifyListeners();
      result = (res as Map).cast<String, dynamic>();
      final images = (result!['images'] as List).cast<Map>();
      final saved = <GalleryItem>[];
      for (final m in images) {
        final meta = m.cast<String, dynamic>();
        final bytes = await api.imageBytes(meta['id'] as String);
        saved.add(await gallery.add(
          bytes,
          kind: kind,
          prompt: (meta['prompt'] as String?)?.isNotEmpty == true ? meta['prompt'] as String : fallbackPrompt,
          model: meta['model'] as String? ?? '',
          seed: (meta['seed'] as num?)?.toInt(),
          width: (meta['width'] as num?)?.toInt() ?? 0,
          height: (meta['height'] as num?)?.toInt() ?? 0,
          parentId: parentId,
          serverImageId: meta['id'] as String?,
          meta: meta,
        ));
      }
      outputs = saved;
      _stop(JobPhase.done);
      if (!completer.isCompleted) completer.complete(saved);
    } catch (e) {
      _fail('Finished on the server but the result could not be saved: $e', completer);
    }
  }

  void _fail(String msg, Completer<List<GalleryItem>> completer) {
    error = msg;
    _stop(JobPhase.error);
    if (!completer.isCompleted) completer.completeError(ApiException(0, 'job_failed', msg));
  }

  void _stop(JobPhase p) {
    phase = p;
    _ticker?.cancel();
    _ticker = null;
    _sub?.cancel();
    _sub = null;
    notifyListeners();
  }

  Future<void> cancel() async {
    if (!busy) return;
    if (_local) {
      stage = 'cancelling';
      message = 'Stopping after the current operation';
      notifyListeners();
      await OnDeviceEngine.instance.cancel();
      return;
    }
    final id = jobId;
    if (id == null) return;
    try {
      await api.cancelJob(id);
    } catch (_) {
      // The cancelled event (or an error) will arrive via the event stream.
    }
  }

  bool _disposed = false;

  @override
  void notifyListeners() {
    if (!_disposed) super.notifyListeners();
  }

  @override
  void dispose() {
    _disposed = true;
    _ticker?.cancel();
    _sub?.cancel();
    super.dispose();
  }
}
