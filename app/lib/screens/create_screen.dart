import 'dart:math';
import 'dart:typed_data';

import 'package:acige_ondevice/acige_ondevice.dart';
import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';

import '../core/api_client.dart';
import '../core/app_state.dart';
import '../core/catalog.dart';
import '../core/gallery_store.dart';
import '../core/job_controller.dart';
import '../core/settings_store.dart';
import '../theme/glass.dart';
import '../widgets/common.dart';
import '../widgets/progress_panel.dart';
import 'models_screen.dart';
import 'viewer_screen.dart';

class CreateScreen extends StatefulWidget {
  const CreateScreen({super.key});

  @override
  State<CreateScreen> createState() => _CreateScreenState();
}

class _CreateScreenState extends State<CreateScreen> {
  final _prompt = TextEditingController();
  final _negative = TextEditingController();
  final _seed = TextEditingController();
  late JobController _job;

  String _style = 'none';
  int _aspect = 0;
  int? _customW;
  int? _customH;
  late String _mode;
  int? _resolution;
  String _model = 'auto';
  int _numImages = 1;
  int _steps = 0;
  bool _guidanceAuto = true;
  double _guidance = 7;
  String _scheduler = 'default';
  bool _decay = false;
  bool _correctionAuto = true;
  double _correction = 1;
  final Map<String, double> _adapters = {};
  Uint8List? _reference;
  double _referenceStrength = 0.5;
  bool _advanced = false;
  int _phoneSteps = 4;

  List<Map<String, dynamic>> _models = const [];
  List<Map<String, dynamic>> _adapterList = const [];
  List<GalleryItem> _results = const [];
  AppState? _app;

  @override
  void initState() {
    super.initState();
    final settings = context.read<SettingsStore>();
    _mode = settings.defaultMode == 'research' ? 'quality' : settings.defaultMode;
    _job = JobController(settings.api, context.read<GalleryStore>());
    WidgetsBinding.instance.addPostFrameCallback((_) => _refreshServerLists());
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final app = context.read<AppState>();
    if (_app != app) {
      _app?.removeListener(_onAppState);
      _app = app..addListener(_onAppState);
      WidgetsBinding.instance.addPostFrameCallback((_) => _onAppState());
    }
  }

  void _onAppState() {
    final app = _app;
    if (app == null || app.pendingRecipe == null) return;
    final auto = app.autoGenerate;
    final r = app.takeRecipe()!;
    setState(() {
      _prompt.text = r['prompt'] as String? ?? _prompt.text;
      _style = 'none';
      if (r['seed'] != null) _seed.text = '${r['seed']}';
      if (r['model'] is String && modelNames.containsKey(r['model']) && r['model'] != 'sd15_mobile') {
        _model = r['model'] as String;
      }
      if (r['negative_prompt'] is String) _negative.text = r['negative_prompt'] as String;
    });
    if (auto) WidgetsBinding.instance.addPostFrameCallback((_) => _generate());
  }

  @override
  void dispose() {
    _app?.removeListener(_onAppState);
    _job.dispose();
    _prompt.dispose();
    _negative.dispose();
    _seed.dispose();
    super.dispose();
  }

  Future<void> _refreshServerLists() async {
    final settings = context.read<SettingsStore>();
    if (settings.status != ConnectionStatus.online) return;
    try {
      final models = await settings.api.models();
      final adapters = await settings.api.adapters();
      if (!mounted) return;
      setState(() {
        _models = models;
        _adapterList = adapters;
      });
    } on ApiException {
      // Shown through the connection pill.
    }
  }

  Set<String> get _installed => {for (final m in _models) if (m['installed'] == true) m['key'] as String};

  Future<void> _pickReference() async {
    final file = await FilePicker.pickFile(type: FileType.image);
    if (file == null) return;
    final bytes = await file.readAsBytes();
    if (mounted) setState(() => _reference = bytes);
  }

  Future<void> _customSize() async {
    final w = TextEditingController(text: '${_customW ?? 768}');
    final h = TextEditingController(text: '${_customH ?? 768}');
    final ok = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Custom dimensions'),
        content: Column(mainAxisSize: MainAxisSize.min, children: [
          TextField(
              controller: w,
              keyboardType: TextInputType.number,
              inputFormatters: [FilteringTextInputFormatter.digitsOnly],
              decoration: const InputDecoration(labelText: 'Width (128-4096)')),
          const SizedBox(height: 12),
          TextField(
              controller: h,
              keyboardType: TextInputType.number,
              inputFormatters: [FilteringTextInputFormatter.digitsOnly],
              decoration: const InputDecoration(labelText: 'Height (128-4096)')),
          const SizedBox(height: 12),
          Text('Each model snaps to its own size multiple and native range; larger outputs are refined or resized.',
              style: Theme.of(context).textTheme.bodySmall),
        ]),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context, false), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(context, true), child: const Text('Use')),
        ],
      ),
    );
    if (ok == true) {
      final cw = int.tryParse(w.text), ch = int.tryParse(h.text);
      if (cw != null && ch != null && cw >= 128 && ch >= 128 && cw <= 4096 && ch <= 4096) {
        setState(() {
          _customW = cw;
          _customH = ch;
          _aspect = -1;
        });
      } else if (mounted) {
        toast(context, 'Width and height must be between 128 and 4096');
      }
    }
    w.dispose();
    h.dispose();
  }

  Future<void> _generate() async {
    final settings = context.read<SettingsStore>();
    if (_job.busy) return;
    final prompt = _prompt.text.trim();
    if (prompt.isEmpty) {
      toast(context, 'Describe the image first');
      return;
    }
    if (settings.onPhone) return _generateOnPhone(settings, prompt);
    if (settings.status != ConnectionStatus.online) {
      toast(context, 'Not connected to your ACIGE server. Check Settings.');
      return;
    }
    _job.api = settings.api;
    settings.impact();
    FocusScope.of(context).unfocus();
    final style = styles.firstWhere((s) => s.id == _style);
    final fullPrompt = style.suffix.isEmpty ? prompt : '$prompt, ${style.suffix}';
    final custom = _aspect < 0 && _customW != null;
    try {
      String? refId;
      if (_reference != null) refId = await settings.api.uploadImage(_reference!, filename: 'reference.png');
      final req = <String, dynamic>{
        'prompt': fullPrompt,
        'negative_prompt': _negative.text.trim(),
        'model': _reference != null ? 'sd15' : _model,
        'mode': _mode,
        'aspect_ratio': custom ? null : aspects[_aspect].ratio,
        'width': custom ? _customW : null,
        'height': custom ? _customH : null,
        'output_long_side': _resolution,
        'num_images': _numImages,
        'steps': _steps == 0 ? null : _steps,
        'guidance': _guidanceAuto ? null : double.parse(_guidance.toStringAsFixed(1)),
        'seed': int.tryParse(_seed.text.trim()),
        'scheduler': _scheduler,
        'guidance_schedule': _decay ? 'linear_decay' : 'constant',
        'adapters': [for (final e in _adapters.entries) {'name': e.key, 'weight': e.value}],
        'correction_iterations': _correctionAuto ? null : _correction.round(),
        'reference_image_id': refId,
        'reference_strength': _referenceStrength,
      }..removeWhere((k, v) => v == null);
      final items = await _job.run(() => settings.api.submitGenerate(req), kind: 'generation', fallbackPrompt: prompt);
      if (!mounted) return;
      setState(() => _results = items);
      if (items.isNotEmpty) settings.impact();
    } on ApiException catch (e) {
      if (mounted) toast(context, e.message);
    }
  }

  Future<void> _generateOnPhone(SettingsStore settings, String prompt) async {
    if (settings.device?.installed != true) {
      await settings.refreshDevice();
      if (!mounted) return;
      if (settings.device?.installed != true) {
        toast(context, 'The on-device model is not installed. See Settings > On this phone.');
        return;
      }
    }
    settings.impact();
    FocusScope.of(context).unfocus();
    final style = styles.firstWhere((s) => s.id == _style);
    final fullPrompt = style.suffix.isEmpty ? prompt : '$prompt, ${style.suffix}';
    final (w, h) = _phoneSize();
    final seed = int.tryParse(_seed.text.trim()) ?? Random().nextInt(1 << 31);
    final items = await _job
        .runLocal(
          prompt: prompt,
          fullPrompt: fullPrompt,
          seed: seed,
          width: w,
          height: h,
          steps: _phoneSteps,
          count: _numImages,
          initImage: _reference,
          strength: double.parse((1.0 - 0.8 * _referenceStrength).toStringAsFixed(3)),
          backend: settings.mobileBackend,
        )
        .catchError((Object _) => <GalleryItem>[]); // the error is shown by the job panel
    if (!mounted) return;
    setState(() => _results = items);
    if (items.isNotEmpty) settings.impact();
    settings.refreshDevice();
  }

  /// On-device sizes: multiples of 64 around the model's native 512x512 area.
  (int, int) _phoneSize() {
    if (_aspect < 0 && _customW != null && _customH != null) {
      final ar = _customW! / _customH!;
      int snap(double v) => ((v / 64).round() * 64).clamp(256, 768);
      return (snap(sqrt(512 * 512 * ar)), snap(sqrt(512 * 512 / ar)));
    }
    return OnDeviceEngine.sizes[aspects[_aspect].ratio] ?? (512, 512);
  }

  Widget _engineSwitch(SettingsStore settings) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: ListenableBuilder(
        listenable: _job,
        builder: (context, _) => SegmentedButton<String>(
          segments: const [
            ButtonSegment(value: 'phone', icon: Icon(Icons.phone_android_outlined), label: Text('On this phone')),
            ButtonSegment(value: 'server', icon: Icon(Icons.dns_outlined), label: Text('PC server')),
          ],
          selected: {settings.engine},
          showSelectedIcon: false,
          onSelectionChanged: _job.busy
              ? null
              : (v) {
                  settings.tap();
                  settings.setEngine(v.first);
                  if (v.first == 'server') _refreshServerLists();
                },
        ),
      ),
    );
  }

  Widget _phoneOptions(ThemeData t, Color muted) {
    final (w, h) = _phoneSize();
    return Glass(
      padding: EdgeInsets.zero,
      child: Column(children: [
        ListTile(
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
          title: const Text('Advanced settings'),
          subtitle: Text('$w x $h  ·  $_phoneSteps steps  ·  ${modelName('sd15_mobile')}',
              style: TextStyle(color: muted)),
          trailing: AnimatedRotation(
              turns: _advanced ? 0.5 : 0, duration: const Duration(milliseconds: 200), child: const Icon(Icons.expand_more)),
          onTap: () => setState(() => _advanced = !_advanced),
        ),
        AnimatedSize(
          duration: const Duration(milliseconds: 250),
          curve: Curves.easeOutCubic,
          child: !_advanced
              ? const SizedBox(width: double.infinity)
              : Padding(
                  padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    LabeledSlider(
                      label: 'Images',
                      value: _numImages.toDouble(),
                      min: 1,
                      max: 4,
                      divisions: 3,
                      format: (v) => '${v.round()}',
                      onChanged: (v) => setState(() => _numImages = v.round()),
                    ),
                    LabeledSlider(
                      label: 'Steps',
                      value: _phoneSteps.toDouble(),
                      min: 2,
                      max: 8,
                      divisions: 6,
                      format: (v) => '${v.round()}',
                      onChanged: (v) => setState(() => _phoneSteps = v.round()),
                    ),
                    Text('4 steps is the sweet spot for this distilled model; each extra step costs one more UNet pass.',
                        style: t.textTheme.bodySmall?.copyWith(color: muted)),
                    const SizedBox(height: 12),
                    Row(children: [
                      Expanded(
                        child: TextField(
                          controller: _seed,
                          keyboardType: TextInputType.number,
                          inputFormatters: [FilteringTextInputFormatter.digitsOnly],
                          decoration: const InputDecoration(labelText: 'Seed', hintText: 'Random'),
                        ),
                      ),
                      const SizedBox(width: 8),
                      IconButton.filledTonal(
                        tooltip: 'Random seed',
                        onPressed: () => setState(() => _seed.text = '${Random().nextInt(1 << 31)}'),
                        icon: const Icon(Icons.casino_outlined),
                      ),
                      IconButton(
                        tooltip: 'Clear seed',
                        onPressed: () => setState(_seed.clear),
                        icon: const Icon(Icons.backspace_outlined),
                      ),
                    ]),
                    if (_reference != null)
                      LabeledSlider(
                        label: 'Reference',
                        value: _referenceStrength,
                        min: 0.05,
                        max: 0.95,
                        format: (v) => '${(v * 100).round()}%',
                        onChanged: (v) => setState(() => _referenceStrength = v),
                      ),
                    const SizedBox(height: 8),
                    Text(
                      'Runs fully offline: Stable Diffusion 1.5 with LCM distillation, 8-bit weights and the TAESD '
                      'decoder. Negative prompts, guidance, LoRA adapters and correction passes need the PC server.',
                      style: t.textTheme.bodySmall?.copyWith(color: muted),
                    ),
                  ]),
                ),
        ),
      ]),
    );
  }

  Widget _phoneEngineCard(SettingsStore s, ThemeData t, Color muted) {
    final d = s.device;
    final installed = d?.installed == true;
    return Glass(
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          const Icon(Icons.phone_android_outlined),
          const SizedBox(width: 10),
          Expanded(
            child: Text(installed ? d!.name : 'On-device model not installed', style: t.textTheme.titleMedium),
          ),
        ]),
        if (d != null && d.ramTotalMb > 0) ...[
          const SizedBox(height: 8),
          Text(
            '${d.device}  ·  RAM ${d.ramSummary}${d.loaded ? '  ·  model loaded' : ''}',
            style: t.textTheme.bodySmall?.copyWith(color: muted),
          ),
          const SizedBox(height: 4),
          Text('CPU: ${d.cpuSummary}', style: t.textTheme.bodySmall?.copyWith(color: muted)),
          Text('GPU: ${d.gpuSummary}', style: t.textTheme.bodySmall?.copyWith(color: muted)),
          Text('NPU: ${d.npuSummary}', style: t.textTheme.bodySmall?.copyWith(color: muted)),
          if (d.backendSummary.isNotEmpty)
            Text('Engine: ${d.backendSummary}', style: t.textTheme.bodySmall?.copyWith(color: muted)),
        ],
        const SizedBox(height: 12),
        OutlinedButton(onPressed: () => context.read<AppState>().go(3), child: const Text('On-device settings')),
      ]),
    );
  }

  @override
  Widget build(BuildContext context) {
    final settings = context.watch<SettingsStore>();
    final phone = settings.onPhone;
    final gallery = context.watch<GalleryStore>();
    final t = Theme.of(context);
    final muted = t.colorScheme.onSurfaceVariant;
    return SafeArea(
      bottom: false,
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 880),
          child: CustomScrollView(
            keyboardDismissBehavior: ScrollViewKeyboardDismissBehavior.onDrag,
            slivers: [
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(20, 12, 20, 0),
                sliver: SliverToBoxAdapter(
                  child: Row(children: [
                    Expanded(child: Text('Create', style: t.textTheme.headlineSmall)),
                    ConnectionPill(
                      status: phone
                          ? (settings.device?.installed == true ? ConnectionStatus.online : ConnectionStatus.offline)
                          : settings.status,
                      label: phone
                          ? (settings.device?.installed == true ? 'On this phone' : 'Model not installed')
                          : _statusLabel(settings),
                      onTap: () {
                        if (phone) {
                          settings.refreshDevice();
                          if (settings.device?.installed != true) context.read<AppState>().go(3);
                          return;
                        }
                        settings.refreshConnection().then((_) => _refreshServerLists());
                        if (settings.status != ConnectionStatus.online) context.read<AppState>().go(3);
                      },
                    ),
                  ]),
                ),
              ),
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(16, 14, 16, 0),
                sliver: SliverList.list(children: [
                  if (OnDeviceEngine.supported) _engineSwitch(settings),
                  _promptCard(t, muted),
                  const SectionLabel('Style'),
                  ChoicePills<String>(
                    values: [for (final s in styles) s.id],
                    selected: _style,
                    label: (id) => styles.firstWhere((s) => s.id == id).label,
                    onSelected: (v) => setState(() {
                      settings.tap();
                      _style = v;
                    }),
                  ),
                  SectionLabel('Aspect ratio',
                      trailing: TextButton(
                          onPressed: _customSize,
                          child: Text(_aspect < 0 && _customW != null ? '${_customW}x$_customH' : 'Custom'))),
                  ChoicePills<int>(
                    values: List.generate(aspects.length, (i) => i),
                    selected: _aspect,
                    label: (i) => '${aspects[i].ratio}  ${aspects[i].label}',
                    onSelected: (v) => setState(() {
                      settings.tap();
                      _aspect = v;
                    }),
                  ),
                  if (!phone) ...[
                    const SectionLabel('Quality'),
                    SegmentedButton<String>(
                      segments: [for (final m in modes) ButtonSegment(value: m.id, label: Text(m.label))],
                      selected: {_mode},
                      showSelectedIcon: false,
                      onSelectionChanged: (s) => setState(() {
                        settings.tap();
                        _mode = s.first;
                      }),
                    ),
                    Padding(
                      padding: const EdgeInsets.fromLTRB(6, 8, 6, 0),
                      child: Text(modes.firstWhere((m) => m.id == _mode).detail,
                          style: t.textTheme.bodySmall?.copyWith(color: muted)),
                    ),
                    const SectionLabel('Output size'),
                    ChoicePills<int?>(
                      values: [for (final r in resolutions) r.$2],
                      selected: _resolution,
                      label: (v) => resolutions.firstWhere((r) => r.$2 == v).$1,
                      onSelected: (v) => setState(() => _resolution = v),
                    ),
                    Padding(
                      padding: const EdgeInsets.fromLTRB(6, 8, 6, 0),
                      child: Text(
                        _resolution == null
                            ? 'Native: each model\'s own generation resolution.'
                            : (_mode == 'ultra'
                                ? 'Above native resolution: Lanczos resize + SD 1.5 tiled generative refinement.'
                                : 'Above native resolution: ordinary resize only. Choose Ultra for generative refinement.'),
                        style: t.textTheme.bodySmall?.copyWith(color: muted),
                      ),
                    ),
                  ],
                  const SizedBox(height: 8),
                  if (phone) _phoneOptions(t, muted) else _advancedSection(t, muted),
                  const SizedBox(height: 18),
                  ListenableBuilder(
                    listenable: _job,
                    builder: (context, _) => AnimatedSwitcher(
                      duration: const Duration(milliseconds: 300),
                      child: _job.busy
                          ? ProgressPanel(job: _job)
                          : FilledButton.icon(
                              key: const ValueKey('create'),
                              onPressed: _generate,
                              icon: const Icon(Icons.auto_awesome),
                              label: const Text('Create image'),
                            ),
                    ),
                  ),
                  ListenableBuilder(
                    listenable: _job,
                    builder: (context, _) => _job.phase == JobPhase.error
                        ? Padding(
                            padding: const EdgeInsets.only(top: 14),
                            child: Glass(
                              child: Row(children: [
                                Icon(Icons.error_outline, color: t.colorScheme.error),
                                const SizedBox(width: 12),
                                Expanded(child: Text(_job.error ?? 'Failed')),
                              ]),
                            ),
                          )
                        : const SizedBox.shrink(),
                  ),
                  if (_results.isNotEmpty) ...[
                    const SectionLabel('Result'),
                    _resultsGrid(),
                  ],
                  if (gallery.items.isNotEmpty) ...[
                    SectionLabel('Recent creations',
                        trailing: TextButton(onPressed: () => context.read<AppState>().go(2), child: const Text('Gallery'))),
                    _recentStrip(gallery),
                  ],
                  const SectionLabel('Inspiration'),
                  _inspiration(gallery, t, muted),
                  const SectionLabel('Engine'),
                  if (phone) _phoneEngineCard(settings, t, muted) else _engineCard(settings, t, muted),
                  const SizedBox(height: 120),
                ]),
              ),
            ],
          ),
        ),
      ),
    );
  }

  String _statusLabel(SettingsStore s) => switch (s.status) {
        ConnectionStatus.online => s.statusMessage.isEmpty ? 'Connected' : s.statusMessage,
        ConnectionStatus.connecting => 'Connecting',
        ConnectionStatus.unpaired => 'Pair this device',
        ConnectionStatus.offline => 'Server offline',
        ConnectionStatus.unknown => 'Checking',
      };

  Widget _promptCard(ThemeData t, Color muted) {
    return Glass(
      padding: const EdgeInsets.fromLTRB(6, 6, 6, 8),
      radius: 28,
      child: Column(children: [
        TextField(
          controller: _prompt,
          minLines: 3,
          maxLines: 8,
          maxLength: 2000,
          textCapitalization: TextCapitalization.sentences,
          style: t.textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w400, height: 1.35),
          decoration: const InputDecoration(
            hintText: 'Describe the image you want to create...',
            fillColor: Colors.transparent,
            enabledBorder: InputBorder.none,
            focusedBorder: InputBorder.none,
            counterText: '',
          ),
        ),
        Row(children: [
          const SizedBox(width: 6),
          if (_reference == null)
            OutlinedButton.icon(
              onPressed: _pickReference,
              icon: const Icon(Icons.add_photo_alternate_outlined, size: 18),
              label: const Text('Reference'),
            )
          else
            InputChip(
              avatar: ClipRRect(
                  borderRadius: BorderRadius.circular(6),
                  child: Image.memory(_reference!, width: 24, height: 24, fit: BoxFit.cover)),
              label: const Text('Reference'),
              onDeleted: () => setState(() => _reference = null),
            ),
          const Spacer(),
          IconButton(
            tooltip: 'Example prompt',
            onPressed: () => setState(() => _prompt.text = examplePrompts[Random().nextInt(examplePrompts.length)]),
            icon: const Icon(Icons.casino_outlined),
          ),
          IconButton(
            tooltip: 'Clear',
            onPressed: () => setState(_prompt.clear),
            icon: const Icon(Icons.close),
          ),
        ]),
      ]),
    );
  }

  Widget _advancedSection(ThemeData t, Color muted) {
    final installed = _installed;
    final modelChoices = ['auto', 'sd15', 'sana', 'pixart', 'wurstchen'];
    return Glass(
      padding: EdgeInsets.zero,
      child: Column(children: [
        ListTile(
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
          title: const Text('Advanced settings'),
          subtitle: Text(
              _model == 'auto' ? 'Automatic model selection' : 'Model: ${modelName(_model)}',
              style: TextStyle(color: muted)),
          trailing: AnimatedRotation(
              turns: _advanced ? 0.5 : 0, duration: const Duration(milliseconds: 200), child: const Icon(Icons.expand_more)),
          onTap: () => setState(() => _advanced = !_advanced),
        ),
        AnimatedSize(
          duration: const Duration(milliseconds: 250),
          curve: Curves.easeOutCubic,
          child: !_advanced
              ? const SizedBox(width: double.infinity)
              : Padding(
                  padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    const SectionLabel('Model', padding: EdgeInsets.fromLTRB(0, 6, 0, 8)),
                    ChoicePills<String>(
                      values: modelChoices,
                      selected: _model,
                      label: modelName,
                      enabled: (k) => k == 'auto' || installed.contains(k),
                      onSelected: (v) => setState(() => _model = v),
                    ),
                    if (_models.isNotEmpty && installed.length < 4)
                      Padding(
                        padding: const EdgeInsets.only(top: 6),
                        child: Text('Greyed-out models are not installed on the server.',
                            style: t.textTheme.bodySmall?.copyWith(color: muted)),
                      ),
                    if (_reference != null)
                      Padding(
                        padding: const EdgeInsets.only(top: 6),
                        child: Text('Reference images use SD 1.5 image-to-image (the only one of the four with img2img).',
                            style: t.textTheme.bodySmall?.copyWith(color: muted)),
                      ),
                    const SizedBox(height: 12),
                    LabeledSlider(
                      label: 'Images',
                      value: _numImages.toDouble(),
                      min: 1,
                      max: 4,
                      divisions: 3,
                      format: (v) => '${v.round()}',
                      onChanged: (v) => setState(() => _numImages = v.round()),
                    ),
                    LabeledSlider(
                      label: 'Steps',
                      value: _steps.toDouble(),
                      min: 0,
                      max: 80,
                      divisions: 80,
                      format: (v) => v == 0 ? 'Auto' : '${v.round()}',
                      onChanged: (v) => setState(() => _steps = v.round()),
                    ),
                    Row(children: [
                      const SizedBox(width: 104, child: Text('Guidance')),
                      const Text('Auto'),
                      Switch(value: _guidanceAuto, onChanged: (v) => setState(() => _guidanceAuto = v)),
                    ]),
                    if (!_guidanceAuto)
                      LabeledSlider(
                        label: 'Scale',
                        value: _guidance,
                        min: 1,
                        max: 15,
                        divisions: 28,
                        format: (v) => v.toStringAsFixed(1),
                        onChanged: (v) => setState(() => _guidance = v),
                      ),
                    if (_model == 'auto' || _model == 'sd15') ...[
                      const SectionLabel('Scheduler (SD 1.5)', padding: EdgeInsets.fromLTRB(0, 10, 0, 8)),
                      ChoicePills<String>(
                        values: [for (final s in sd15Schedulers) s.$1],
                        selected: _scheduler,
                        label: (id) => sd15Schedulers.firstWhere((s) => s.$1 == id).$2,
                        onSelected: (v) => setState(() => _scheduler = v),
                      ),
                      SwitchListTile(
                        contentPadding: EdgeInsets.zero,
                        title: const Text('Dynamic guidance (linear decay)'),
                        subtitle: Text('SD 1.5 only', style: TextStyle(color: muted)),
                        value: _decay,
                        onChanged: (v) => setState(() => _decay = v),
                      ),
                    ],
                    const SizedBox(height: 8),
                    TextField(
                      controller: _negative,
                      maxLines: 2,
                      decoration: const InputDecoration(
                          labelText: 'Negative prompt', hintText: 'Leave empty for the SD 1.5 default'),
                    ),
                    const SizedBox(height: 12),
                    Row(children: [
                      Expanded(
                        child: TextField(
                          controller: _seed,
                          keyboardType: TextInputType.number,
                          inputFormatters: [FilteringTextInputFormatter.digitsOnly],
                          decoration: const InputDecoration(labelText: 'Seed', hintText: 'Random'),
                        ),
                      ),
                      const SizedBox(width: 8),
                      IconButton.filledTonal(
                        tooltip: 'Random seed',
                        onPressed: () => setState(() => _seed.text = '${Random().nextInt(1 << 31)}'),
                        icon: const Icon(Icons.casino_outlined),
                      ),
                      IconButton(
                        tooltip: 'Clear seed',
                        onPressed: () => setState(_seed.clear),
                        icon: const Icon(Icons.backspace_outlined),
                      ),
                    ]),
                    const SizedBox(height: 8),
                    Row(children: [
                      const SizedBox(width: 104, child: Text('Correction')),
                      const Text('Auto'),
                      Switch(value: _correctionAuto, onChanged: (v) => setState(() => _correctionAuto = v)),
                    ]),
                    if (!_correctionAuto)
                      LabeledSlider(
                        label: 'Iterations',
                        value: _correction,
                        min: 0,
                        max: 5,
                        divisions: 5,
                        format: (v) => '${v.round()}',
                        onChanged: (v) => setState(() => _correction = v),
                      ),
                    if (_reference != null)
                      LabeledSlider(
                        label: 'Reference',
                        value: _referenceStrength,
                        min: 0.05,
                        max: 0.95,
                        format: (v) => '${(v * 100).round()}%',
                        onChanged: (v) => setState(() => _referenceStrength = v),
                      ),
                    if (_adapterList.isNotEmpty) ...[
                      const SectionLabel('LoRA adapters', padding: EdgeInsets.fromLTRB(0, 10, 0, 4)),
                      for (final a in _adapterList) _adapterRow(a, muted),
                    ],
                  ]),
                ),
        ),
      ]),
    );
  }

  Widget _adapterRow(Map<String, dynamic> a, Color muted) {
    final name = a['name'] as String;
    final on = _adapters.containsKey(name);
    return Column(children: [
      CheckboxListTile(
        contentPadding: EdgeInsets.zero,
        value: on,
        title: Text(name),
        subtitle: Text('${modelName(a['architecture'] as String? ?? '')} - rank ${a['rank'] ?? '?'}',
            style: TextStyle(color: muted)),
        onChanged: (v) => setState(() {
          if (v == true) {
            _adapters[name] = 0.8;
          } else {
            _adapters.remove(name);
          }
        }),
      ),
      if (on)
        LabeledSlider(
          label: 'Strength',
          value: _adapters[name]!,
          min: 0,
          max: 1.5,
          format: (v) => v.toStringAsFixed(2),
          onChanged: (v) => setState(() => _adapters[name] = v),
        ),
    ]);
  }

  Widget _resultsGrid() {
    return LayoutBuilder(builder: (context, c) {
      final cols = _results.length == 1 ? 1 : 2;
      final w = (c.maxWidth - (cols - 1) * 10) / cols;
      return Wrap(spacing: 10, runSpacing: 10, children: [
        for (final item in _results)
          SizedBox(
            width: w,
            child: GestureDetector(
              onTap: () => Navigator.of(context)
                  .push(MaterialPageRoute(builder: (_) => ViewerScreen(item: item, heroTag: 'res-${item.id}'))),
              child: Hero(
                tag: 'res-${item.id}',
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(22),
                  child: Stack(children: [
                    AspectRatio(aspectRatio: item.aspect, child: LocalImage(item.file, aspectRatio: item.aspect)),
                    Positioned(
                      left: 10,
                      bottom: 10,
                      child: Glass(
                        radius: 14,
                        blur: 12,
                        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                        child: Text(_resultCaption(item), style: Theme.of(context).textTheme.labelSmall),
                      ),
                    ),
                  ]),
                ),
              ),
            ),
          ),
      ]);
    });
  }

  String _resultCaption(GalleryItem item) {
    final q = (item.meta['quality'] as Map?)?['rank_score'];
    final score = q is num ? '  score ${q.toStringAsFixed(2)}' : '';
    return '${modelName(item.model)}  ${item.width}x${item.height}$score';
  }

  Widget _recentStrip(GalleryStore gallery) {
    final items = gallery.items.take(12).toList();
    return SizedBox(
      height: 112,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        itemCount: items.length,
        separatorBuilder: (_, __) => const SizedBox(width: 10),
        itemBuilder: (context, i) => GestureDetector(
          onTap: () => Navigator.of(context)
              .push(MaterialPageRoute(builder: (_) => ViewerScreen(item: items[i], heroTag: 'recent-${items[i].id}'))),
          child: Hero(
            tag: 'recent-${items[i].id}',
            child: ClipRRect(
              borderRadius: BorderRadius.circular(18),
              child: SizedBox(width: 112, height: 112, child: LocalImage(items[i].file, cacheWidth: 300)),
            ),
          ),
        ),
      ),
    );
  }

  Widget _inspiration(GalleryStore gallery, ThemeData t, Color muted) {
    final favs = gallery.items.where((i) => i.favourite && i.prompt.isNotEmpty).take(6).toList();
    final cards = <Widget>[
      for (final f in favs)
        _InspirationCard(
          title: f.prompt,
          image: f.file,
          onTap: () => setState(() {
            _prompt.text = f.prompt;
            _style = 'none';
          }),
        ),
      for (final p in examplePrompts) _InspirationCard(title: p, onTap: () => setState(() => _prompt.text = p)),
    ];
    return SizedBox(
      height: 132,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        itemCount: cards.length,
        separatorBuilder: (_, __) => const SizedBox(width: 10),
        itemBuilder: (_, i) => cards[i],
      ),
    );
  }

  Widget _engineCard(SettingsStore s, ThemeData t, Color muted) {
    final sys = s.system;
    final installed = _installed.length;
    return Glass(
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          const Icon(Icons.memory_outlined),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              s.status == ConnectionStatus.online
                  ? (sys?['gpu_name'] as String? ?? 'CPU only (slow)')
                  : 'Not connected',
              style: t.textTheme.titleMedium,
            ),
          ),
        ]),
        if (sys != null) ...[
          const SizedBox(height: 8),
          Text(
            'VRAM ${(sys['total_vram_gb'] as num? ?? 0).toStringAsFixed(1)} GB  ·  '
            'RAM ${(sys['ram_available_gb'] as num? ?? 0).toStringAsFixed(1)}/${(sys['ram_total_gb'] as num? ?? 0).toStringAsFixed(1)} GB free  ·  '
            'Disk ${(sys['disk_free_gb'] as num? ?? 0).toStringAsFixed(0)} GB free',
            style: t.textTheme.bodySmall?.copyWith(color: muted),
          ),
          const SizedBox(height: 4),
          Text('Models installed: $installed of 4', style: t.textTheme.bodySmall?.copyWith(color: muted)),
        ],
        const SizedBox(height: 12),
        OutlinedButton(
          onPressed: s.status == ConnectionStatus.online
              ? () => Navigator.of(context)
                  .push(MaterialPageRoute(builder: (_) => const ModelsScreen()))
                  .then((_) => _refreshServerLists())
              : () => context.read<AppState>().go(3),
          child: Text(s.status == ConnectionStatus.online ? 'Manage models' : 'Connect to a server'),
        ),
      ]),
    );
  }
}

class _InspirationCard extends StatelessWidget {
  const _InspirationCard({required this.title, required this.onTap, this.image});

  final String title;
  final String? image;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context);
    return GestureDetector(
      onTap: onTap,
      child: SizedBox(
        width: 210,
        child: ClipRRect(
          borderRadius: BorderRadius.circular(22),
          child: Stack(fit: StackFit.expand, children: [
            if (image != null) LocalImage(image!, cacheWidth: 420) else ColoredBox(color: t.colorScheme.onSurface.withValues(alpha: 0.05)),
            Align(
              alignment: Alignment.bottomLeft,
              child: Padding(
                padding: const EdgeInsets.all(8),
                child: Glass(
                  radius: 16,
                  blur: 14,
                  padding: const EdgeInsets.all(10),
                  child: Text(title, maxLines: 3, overflow: TextOverflow.ellipsis, style: t.textTheme.bodySmall),
                ),
              ),
            ),
          ]),
        ),
      ),
    );
  }
}
