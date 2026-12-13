import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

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

  /// Submits a job, follows its events, downloads the images into the gallery.
  Future<List<GalleryItem>> run(
    Future<String> Function() submit, {
    required String kind,
    String? parentId,
    String fallbackPrompt = '',
  }) async {
    reset();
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
    final id = jobId;
    if (id == null || !busy) return;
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
