import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../core/api_client.dart';
import '../core/app_state.dart';
import '../core/catalog.dart';
import '../core/gallery_store.dart';
import '../core/image_ops.dart' as ops;
import '../core/job_controller.dart';
import '../core/platform_bridge.dart';
import '../core/settings_store.dart';
import '../theme/glass.dart';
import '../widgets/before_after.dart';
import '../widgets/common.dart';
import '../widgets/mask_canvas.dart';
import '../widgets/progress_panel.dart';

enum EditPanel { ai, select, adjust, filters, crop, text, blend }

/// Image editing studio: AI edits (server), masks, and exact local adjustments with undo/redo.
class EditScreen extends StatefulWidget {
  const EditScreen({super.key});

  @override
  State<EditScreen> createState() => _EditScreenState();
}

class _EditScreenState extends State<EditScreen> {
  GalleryItem? _source;
  final List<Uint8List> _history = [];
  final Map<int, String> _uploaded = {}; // history index -> server image id
  int _index = -1;
  Size _size = Size.zero;
  bool _working = false;
  bool _compare = false;
  EditPanel _panel = EditPanel.ai;

  final _mask = MaskController();
  MaskTool _tool = MaskTool.brush;
  double _brush = 0.035;

  final _instruction = TextEditingController();
  final _regionPrompt = TextEditingController();
  final _text = TextEditingController();
  String? _planHint;
  ops.Adjustments _adj = const ops.Adjustments();
  double _textSize = 0.08;
  bool _textWhite = true;
  ops.TextPlacement _textPlace = ops.TextPlacement.bottom;
  Uint8List? _blendImage;
  double _blendOpacity = 0.5;

  late JobController _job;
  AppState? _app;
  Timer? _debounce;

  Uint8List? get _current => _index >= 0 ? _history[_index] : null;

  @override
  void initState() {
    super.initState();
    _job = JobController(context.read<SettingsStore>().api, context.read<GalleryStore>());
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final app = context.read<AppState>();
    if (_app != app) {
      _app?.removeListener(_onApp);
      _app = app..addListener(_onApp);
      WidgetsBinding.instance.addPostFrameCallback((_) => _onApp());
    }
  }

  void _onApp() {
    final t = _app?.editTarget;
    if (t != null) {
      _app!.takeEditTarget();
      _open(t);
    }
  }

  @override
  void dispose() {
    _app?.removeListener(_onApp);
    _debounce?.cancel();
    _job.dispose();
    _mask.dispose();
    _instruction.dispose();
    _regionPrompt.dispose();
    _text.dispose();
    super.dispose();
  }

  // ------------------------------------------------------------------ history
  Future<void> _open(GalleryItem item) async {
    final bytes = await readLocalBytes(item.file);
    final (w, h) = await ops.ImageOps.size(bytes);
    if (!mounted) return;
    setState(() {
      _source = item;
      _history
        ..clear()
        ..add(bytes);
      _uploaded.clear();
      if (item.serverImageId != null) _uploaded[0] = item.serverImageId!;
      _index = 0;
      _size = Size(w.toDouble(), h.toDouble());
      _mask.clear();
      _compare = false;
      _adj = const ops.Adjustments();
    });
  }

  Future<void> _push(Uint8List bytes, {String? serverId}) async {
    final (w, h) = await ops.ImageOps.size(bytes);
    if (!mounted) return;
    setState(() {
      _history.removeRange(_index + 1, _history.length);
      _uploaded.removeWhere((k, _) => k > _index);
      _history.add(bytes);
      _index = _history.length - 1;
      if (serverId != null) _uploaded[_index] = serverId;
      final newSize = Size(w.toDouble(), h.toDouble());
      if (newSize != _size) _mask.clear();
      _size = newSize;
    });
  }

  Future<void> _undoRedo(int delta) async {
    final ni = _index + delta;
    if (ni < 0 || ni >= _history.length) return;
    final (w, h) = await ops.ImageOps.size(_history[ni]);
    if (!mounted) return;
    setState(() {
      _index = ni;
      final s = Size(w.toDouble(), h.toDouble());
      if (s != _size) _mask.clear();
      _size = s;
    });
  }

  Future<void> _local(Future<Uint8List> Function(Uint8List) op) async {
    final cur = _current;
    if (cur == null || _working) return;
    setState(() => _working = true);
    try {
      await _push(await op(cur));
      if (mounted) context.read<SettingsStore>().tap();
    } catch (e) {
      if (mounted) toast(context, 'Operation failed: $e');
    } finally {
      if (mounted) setState(() => _working = false);
    }
  }

  // ------------------------------------------------------------------ server
  Future<String> _ensureUploaded(ApiClient api) async {
    final existing = _uploaded[_index];
    if (existing != null) return existing;
    final id = await api.uploadImage(_current!, filename: 'edit.png');
    _uploaded[_index] = id;
    return id;
  }

  Future<void> _runServer(String kind, {String? instruction, String? regionPrompt}) async {
    final settings = context.read<SettingsStore>();
    if (_current == null || _job.busy) return;
    if (settings.status != ConnectionStatus.online) {
      toast(context, 'AI editing needs your ACIGE server. Local tools still work offline.');
      return;
    }
    _job.api = settings.api;
    settings.impact();
    FocusScope.of(context).unfocus();
    try {
      final api = settings.api;
      final id = await _ensureUploaded(api);
      final mask = _mask.isEmpty ? null : await _mask.renderPng(_size.width.round(), _size.height.round());
      final ctx = _source?.prompt ?? '';
      final List<GalleryItem> items;
      if (kind == 'correct') {
        items = await _job.run(
          () => api.submitCorrect({'image_id': id, 'prompt': ctx, 'iterations': 3}, mask),
          kind: 'edit',
          parentId: _source?.id,
          fallbackPrompt: ctx,
        );
      } else {
        final req = <String, dynamic>{
          'image_id': id,
          'context_prompt': ctx,
          if (instruction != null) 'instruction': instruction,
          if (regionPrompt != null) 'region_prompt': regionPrompt,
        };
        items = await _job.run(() => api.submitEdit(req, mask), kind: 'edit', parentId: _source?.id, fallbackPrompt: ctx);
      }
      if (items.isNotEmpty) {
        final bytes = await readLocalBytes(items.first.file);
        await _push(bytes, serverId: items.first.serverImageId);
        _mask.clear();
        final note = items.first.meta['plan'] is Map ? (items.first.meta['plan'] as Map)['message'] as String? : null;
        if (mounted && note != null && note.isNotEmpty) toast(context, note);
      }
    } on ApiException catch (e) {
      if (mounted) toast(context, e.message);
    }
  }

  Future<void> _previewPlan(String text) async {
    final settings = context.read<SettingsStore>();
    if (text.trim().isEmpty || settings.status != ConnectionStatus.online) {
      setState(() => _planHint = null);
      return;
    }
    try {
      final plan = await settings.api.parseInstruction(text, !_mask.isEmpty);
      if (!mounted || _instruction.text != text) return;
      final supported = plan['supported'] == true;
      final needsMask = plan['needs_mask'] == true;
      setState(() => _planHint = !supported
          ? 'Not supported: ${plan['message']}'
          : needsMask
              ? 'Brush over the area first. ${plan['message'] ?? ''}'
              : _describePlan(plan));
    } on ApiException {
      // Preview is optional.
    }
  }

  String _describePlan(Map<String, dynamic> p) {
    final op = p['op'] as String;
    final src = switch (p['mask_source']) {
      'user' => 'in your selection',
      'attention' => 'located automatically from the word "${p['target']}" (approximate)',
      'background' => 'in the detected background',
      'outpaint' => 'in the new canvas area',
      _ => 'on the whole image',
    };
    final what = switch (op) {
      'adjust' => 'Exact adjustment',
      'cutout' => 'Background cut-out',
      'outpaint' => 'Extend canvas',
      'upscale' => 'Upscale + refine',
      'auto_correct' => 'Automatic correction',
      _ => '${op[0].toUpperCase()}${op.substring(1)} with SD 1.5',
    };
    return '$what $src';
  }

  Future<void> _save() async {
    final cur = _current;
    if (cur == null) return;
    final gallery = context.read<GalleryStore>();
    await gallery.add(cur,
        kind: 'edit',
        prompt: _source?.prompt ?? '',
        model: _source?.model ?? '',
        width: _size.width.round(),
        height: _size.height.round(),
        parentId: _source?.id,
        meta: {'local_edit': true, 'source': _source?.id});
    if (mounted) toast(context, 'Saved to gallery');
  }

  Future<void> _pickFromGallery() async {
    final gallery = context.read<GalleryStore>();
    final picked = await showModalBottomSheet<GalleryItem>(
      context: context,
      isScrollControlled: true,
      builder: (context) => SizedBox(
        height: MediaQuery.sizeOf(context).height * 0.7,
        child: gallery.items.isEmpty
            ? const EmptyState(icon: Icons.photo_library_outlined, title: 'Gallery is empty', message: 'Create or import an image first.')
            : GridView.builder(
                padding: const EdgeInsets.all(12),
                gridDelegate:
                    const SliverGridDelegateWithMaxCrossAxisExtent(maxCrossAxisExtent: 160, mainAxisSpacing: 8, crossAxisSpacing: 8),
                itemCount: gallery.items.length,
                itemBuilder: (context, i) => GestureDetector(
                  onTap: () => Navigator.pop(context, gallery.items[i]),
                  child: ClipRRect(
                      borderRadius: BorderRadius.circular(14), child: LocalImage(gallery.items[i].file, cacheWidth: 320)),
                ),
              ),
      ),
    );
    if (picked != null) await _open(picked);
  }

  Future<void> _importFile() async {
    final file = await FilePicker.pickFile(type: FileType.image);
    if (file == null) return;
    final bytes = await file.readAsBytes();
    if (!mounted) return;
    final gallery = context.read<GalleryStore>();
    final png = await ops.ImageOps.toPng(bytes);
    final (w, h) = await ops.ImageOps.size(png);
    final item = await gallery.add(png, kind: 'import', width: w, height: h, model: 'upload');
    await _open(item);
  }

  // ------------------------------------------------------------------ UI
  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context);
    final wide = MediaQuery.sizeOf(context).width >= 980;
    return SafeArea(
      bottom: false,
      child: Column(children: [
        _topBar(t),
        Expanded(
          child: _current == null
              ? EmptyState(
                  icon: Icons.auto_fix_high_outlined,
                  title: 'Edit an image',
                  message: 'Open something from your gallery or import a photo. AI edits run on your server; '
                      'crop, adjustments, filters and text work offline.',
                  action: Wrap(spacing: 10, runSpacing: 10, alignment: WrapAlignment.center, children: [
                    FilledButton.icon(
                        onPressed: _pickFromGallery, icon: const Icon(Icons.photo_library_outlined), label: const Text('From gallery')),
                    OutlinedButton.icon(
                        onPressed: _importFile, icon: const Icon(Icons.file_open_outlined), label: const Text('Import')),
                  ]),
                )
              : wide
                  ? Row(children: [
                      Expanded(child: _canvas()),
                      SizedBox(width: 380, child: SingleChildScrollView(padding: const EdgeInsets.all(12), child: _panelBody(t))),
                    ])
                  : Column(children: [
                      Expanded(child: _canvas()),
                      ConstrainedBox(
                        constraints: BoxConstraints(maxHeight: MediaQuery.sizeOf(context).height * 0.42),
                        child: SingleChildScrollView(padding: const EdgeInsets.fromLTRB(12, 8, 12, 96), child: _panelBody(t)),
                      ),
                    ]),
        ),
      ]),
    );
  }

  Widget _topBar(ThemeData t) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(20, 12, 8, 4),
      child: Row(children: [
        Expanded(child: Text('Edit', style: t.textTheme.headlineSmall)),
        if (_current != null) ...[
          IconButton(tooltip: 'Undo', onPressed: _index > 0 ? () => _undoRedo(-1) : null, icon: const Icon(Icons.undo)),
          IconButton(
              tooltip: 'Redo',
              onPressed: _index < _history.length - 1 ? () => _undoRedo(1) : null,
              icon: const Icon(Icons.redo)),
          IconButton(
            tooltip: 'Before / after',
            isSelected: _compare,
            onPressed: _history.length > 1 ? () => setState(() => _compare = !_compare) : null,
            icon: const Icon(Icons.compare_outlined),
          ),
          IconButton(tooltip: 'Open', onPressed: _pickFromGallery, icon: const Icon(Icons.folder_open_outlined)),
          IconButton(tooltip: 'Save to gallery', onPressed: _index > 0 ? _save : null, icon: const Icon(Icons.save_outlined)),
        ],
      ]),
    );
  }

  Widget _canvas() {
    final cur = _current!;
    Widget canvas;
    if (_compare && _history.length > 1) {
      canvas = Padding(
        padding: const EdgeInsets.all(12),
        child: Center(
          child: BeforeAfter(
            before: MemoryImage(_history.first),
            after: MemoryImage(cur),
            aspectRatio: _size.width / _size.height,
          ),
        ),
      );
    } else {
      final maskVisible = _panel == EditPanel.ai || _panel == EditPanel.select;
      canvas = Padding(
        padding: const EdgeInsets.all(12),
        child: MaskCanvas(
          image: MemoryImage(cur),
          imageSize: _size,
          controller: _mask,
          tool: maskVisible ? _tool : MaskTool.pan,
          brushFraction: _brush,
        ),
      );
      if (_panel == EditPanel.adjust && !_adj.isIdentity) {
        canvas = ColorFiltered(colorFilter: ColorFilter.matrix(previewMatrix(_adj)), child: canvas);
      }
    }
    return Stack(children: [
      Positioned.fill(child: canvas),
      if (_working)
        const Positioned(top: 20, right: 20, child: SizedBox(width: 22, height: 22, child: CircularProgressIndicator(strokeWidth: 2))),
    ]);
  }

  Widget _panelBody(ThemeData t) {
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      ChoicePills<EditPanel>(
        values: EditPanel.values,
        selected: _panel,
        label: (p) => switch (p) {
          EditPanel.ai => 'AI edit',
          EditPanel.select => 'Select',
          EditPanel.adjust => 'Adjust',
          EditPanel.filters => 'Filters',
          EditPanel.crop => 'Crop & size',
          EditPanel.text => 'Text',
          EditPanel.blend => 'Blend',
        },
        onSelected: (p) => setState(() {
          _panel = p;
          if (p != EditPanel.adjust) _adj = const ops.Adjustments();
        }),
      ),
      const SizedBox(height: 10),
      ListenableBuilder(
        listenable: _job,
        builder: (context, _) => _job.busy
            ? ProgressPanel(job: _job)
            : AnimatedSwitcher(
                duration: const Duration(milliseconds: 200),
                child: KeyedSubtree(key: ValueKey(_panel), child: _panelFor(t)),
              ),
      ),
    ]);
  }

  Widget _panelFor(ThemeData t) => switch (_panel) {
        EditPanel.ai => _aiPanel(t),
        EditPanel.select => _selectPanel(t),
        EditPanel.adjust => _adjustPanel(t),
        EditPanel.filters => _filtersPanel(t),
        EditPanel.crop => _cropPanel(t),
        EditPanel.text => _textPanel(t),
        EditPanel.blend => _blendPanel(t),
      };

  Widget _brushTools(ThemeData t) => Column(children: [
        Row(children: [
          SegmentedButton<MaskTool>(
            segments: const [
              ButtonSegment(value: MaskTool.brush, icon: Icon(Icons.brush_outlined), label: Text('Brush')),
              ButtonSegment(value: MaskTool.eraser, icon: Icon(Icons.auto_fix_normal_outlined), label: Text('Erase')),
              ButtonSegment(value: MaskTool.pan, icon: Icon(Icons.pan_tool_outlined), label: Text('Zoom')),
            ],
            selected: {_tool},
            showSelectedIcon: false,
            onSelectionChanged: (s) => setState(() => _tool = s.first),
          ),
          const Spacer(),
          ListenableBuilder(
            listenable: _mask,
            builder: (context, _) => Row(mainAxisSize: MainAxisSize.min, children: [
              IconButton(tooltip: 'Undo stroke', onPressed: _mask.canUndo ? _mask.undo : null, icon: const Icon(Icons.undo, size: 20)),
              IconButton(tooltip: 'Clear selection', onPressed: _mask.canUndo ? _mask.clear : null, icon: const Icon(Icons.layers_clear_outlined, size: 20)),
            ]),
          ),
        ]),
        LabeledSlider(
          label: 'Brush size',
          value: _brush,
          min: 0.005,
          max: 0.15,
          format: (v) => '${(v * 2 * _size.width).round()}px',
          onChanged: (v) => setState(() => _brush = v),
        ),
      ]);

  Widget _aiPanel(ThemeData t) {
    final muted = t.colorScheme.onSurfaceVariant;
    return Glass(
      child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        TextField(
          controller: _instruction,
          minLines: 1,
          maxLines: 3,
          onChanged: (v) {
            _debounce?.cancel();
            _debounce = Timer(const Duration(milliseconds: 450), () => _previewPlan(v));
          },
          onSubmitted: (v) => v.trim().isEmpty ? null : _runServer('edit', instruction: v.trim()),
          decoration: InputDecoration(
            hintText: 'Describe the edit, e.g. "Change the background to a beach"',
            suffixIcon: IconButton(
              icon: const Icon(Icons.arrow_upward),
              onPressed: () {
                final v = _instruction.text.trim();
                if (v.isNotEmpty) _runServer('edit', instruction: v);
              },
            ),
          ),
        ),
        if (_planHint != null)
          Padding(
            padding: const EdgeInsets.fromLTRB(6, 8, 6, 0),
            child: Text(_planHint!, style: t.textTheme.bodySmall?.copyWith(color: muted)),
          ),
        const SizedBox(height: 10),
        SizedBox(
          height: 36,
          child: ListView.separated(
            scrollDirection: Axis.horizontal,
            itemCount: editExamples.length,
            separatorBuilder: (_, __) => const SizedBox(width: 8),
            itemBuilder: (context, i) => ActionChip(
              label: Text(editExamples[i]),
              onPressed: () {
                _instruction.text = editExamples[i];
                _previewPlan(editExamples[i]);
              },
            ),
          ),
        ),
        const SectionLabel('Selection (optional for most edits)'),
        _brushTools(t),
        const SectionLabel('Regenerate selection'),
        TextField(
          controller: _regionPrompt,
          decoration: const InputDecoration(hintText: 'What should appear in the brushed area?'),
        ),
        const SizedBox(height: 8),
        ListenableBuilder(
          listenable: _mask,
          builder: (context, _) => Wrap(spacing: 8, runSpacing: 8, children: [
            FilledButton.icon(
              onPressed: _mask.isEmpty || _regionPrompt.text.trim().isEmpty
                  ? null
                  : () => _runServer('edit', regionPrompt: _regionPrompt.text.trim()),
              icon: const Icon(Icons.brush),
              label: const Text('Regenerate'),
            ),
            OutlinedButton.icon(
              onPressed: () => _runServer('correct'),
              icon: const Icon(Icons.auto_fix_high),
              label: Text(_mask.isEmpty ? 'Auto-fix' : 'Fix selection'),
            ),
          ]),
        ),
        const SizedBox(height: 8),
        Text(
          'Generative edits use Stable Diffusion 1.5 masked denoising; pixels outside the selection are kept exactly. '
          'Automatic fixes target blur, noise and exposure. They cannot reliably detect wrong anatomy, so brush over '
          'problem areas such as hands yourself.',
          style: t.textTheme.bodySmall?.copyWith(color: muted),
        ),
      ]),
    );
  }

  Widget _selectPanel(ThemeData t) => Glass(
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          _brushTools(t),
          const SizedBox(height: 6),
          Text('Brush over the area to change. The selection is used by AI edits and region regeneration.',
              style: t.textTheme.bodySmall?.copyWith(color: t.colorScheme.onSurfaceVariant)),
          const SizedBox(height: 10),
          OutlinedButton.icon(
            onPressed: () => _runServer('edit', instruction: 'Remove the background'),
            icon: const Icon(Icons.content_cut),
            label: const Text('Remove background (selection or auto)'),
          ),
        ]),
      );

  Widget _adjustPanel(ThemeData t) => Glass(
        child: Column(children: [
          LabeledSlider(
              label: 'Brightness',
              value: _adj.brightness,
              min: -1,
              max: 1,
              onChanged: (v) => setState(() => _adj = _adj.copyWith(brightness: v))),
          LabeledSlider(
              label: 'Contrast',
              value: _adj.contrast,
              min: -1,
              max: 1,
              onChanged: (v) => setState(() => _adj = _adj.copyWith(contrast: v))),
          LabeledSlider(
              label: 'Saturation',
              value: _adj.saturation,
              min: -1,
              max: 1,
              onChanged: (v) => setState(() => _adj = _adj.copyWith(saturation: v))),
          LabeledSlider(
              label: 'Exposure',
              value: _adj.exposure,
              min: -2,
              max: 2,
              format: (v) => '${v.toStringAsFixed(1)} EV',
              onChanged: (v) => setState(() => _adj = _adj.copyWith(exposure: v))),
          LabeledSlider(
              label: 'Warmth',
              value: _adj.warmth,
              min: -1,
              max: 1,
              onChanged: (v) => setState(() => _adj = _adj.copyWith(warmth: v))),
          LabeledSlider(
              label: 'Sharpness',
              value: _adj.sharpness,
              min: 0,
              max: 1,
              onChanged: (v) => setState(() => _adj = _adj.copyWith(sharpness: v))),
          const SizedBox(height: 8),
          Row(children: [
            TextButton(onPressed: () => setState(() => _adj = const ops.Adjustments()), child: const Text('Reset')),
            const Spacer(),
            FilledButton(
              onPressed: _adj.isIdentity
                  ? null
                  : () async {
                      final a = _adj;
                      await _local((b) => ops.ImageOps.adjust(b, a));
                      if (mounted) setState(() => _adj = const ops.Adjustments());
                    },
              child: const Text('Apply'),
            ),
          ]),
          Text('Preview is approximate (sharpness is not previewed); Apply computes the exact result.',
              style: t.textTheme.bodySmall?.copyWith(color: t.colorScheme.onSurfaceVariant)),
        ]),
      );

  Widget _filtersPanel(ThemeData t) => Glass(
        child: Wrap(spacing: 8, runSpacing: 8, children: [
          for (final f in ops.ImageFilter.values)
            ActionChip(
              label: Text('${f.name[0].toUpperCase()}${f.name.substring(1)}'),
              onPressed: () => _local((b) => ops.ImageOps.filter(b, f)),
            ),
        ]),
      );

  Widget _cropPanel(ThemeData t) {
    const crops = <(String, double)>[('1:1', 1), ('4:5', 0.8), ('3:2', 1.5), ('2:3', 2 / 3), ('16:9', 16 / 9), ('9:16', 9 / 16)];
    return Glass(
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        const SectionLabel('Crop (centred)', padding: EdgeInsets.fromLTRB(0, 0, 0, 8)),
        Wrap(spacing: 8, runSpacing: 8, children: [
          for (final c in crops) ActionChip(label: Text(c.$1), onPressed: () => _local((b) => ops.ImageOps.cropToAspect(b, c.$2))),
        ]),
        const SectionLabel('Rotate'),
        Wrap(spacing: 8, children: [
          OutlinedButton.icon(
              onPressed: () => _local((b) => ops.ImageOps.rotate(b, -90)),
              icon: const Icon(Icons.rotate_left),
              label: const Text('Left')),
          OutlinedButton.icon(
              onPressed: () => _local((b) => ops.ImageOps.rotate(b, 90)),
              icon: const Icon(Icons.rotate_right),
              label: const Text('Right')),
          OutlinedButton.icon(
              onPressed: () => _local(ops.ImageOps.flip), icon: const Icon(Icons.flip), label: const Text('Flip')),
        ]),
        const SectionLabel('Resize (ordinary resampling, no new detail)'),
        Wrap(spacing: 8, children: [
          for (final s in const [0.5, 0.75, 1.5, 2.0])
            ActionChip(label: Text('${(s * 100).round()}%'), onPressed: () => _local((b) => ops.ImageOps.resize(b, s))),
        ]),
        const SizedBox(height: 8),
        Text('Current size: ${_size.width.round()} x ${_size.height.round()}. For generated detail use the AI edit '
            '"Upscale 2x" or "Extend the image horizontally".',
            style: t.textTheme.bodySmall?.copyWith(color: t.colorScheme.onSurfaceVariant)),
      ]),
    );
  }

  Widget _textPanel(ThemeData t) => Glass(
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          TextField(controller: _text, decoration: const InputDecoration(hintText: 'Text to overlay')),
          const SizedBox(height: 8),
          LabeledSlider(
            label: 'Size',
            value: _textSize,
            min: 0.03,
            max: 0.25,
            format: (v) => '${(v * 100).round()}%',
            onChanged: (v) => setState(() => _textSize = v),
          ),
          Row(children: [
            SegmentedButton<ops.TextPlacement>(
              segments: const [
                ButtonSegment(value: ops.TextPlacement.top, label: Text('Top')),
                ButtonSegment(value: ops.TextPlacement.center, label: Text('Centre')),
                ButtonSegment(value: ops.TextPlacement.bottom, label: Text('Bottom')),
              ],
              selected: {_textPlace},
              showSelectedIcon: false,
              onSelectionChanged: (s) => setState(() => _textPlace = s.first),
            ),
            const Spacer(),
            IconButton(
              tooltip: 'Text colour',
              onPressed: () => setState(() => _textWhite = !_textWhite),
              icon: Icon(_textWhite ? Icons.circle_outlined : Icons.circle),
            ),
          ]),
          const SizedBox(height: 8),
          FilledButton(
            onPressed: () {
              final text = _text.text.trim();
              if (text.isEmpty) return;
              final size = _textSize, white = _textWhite, place = _textPlace;
              _local((b) => ops.ImageOps.text(b, text, relSize: size, white: white, place: place));
            },
            child: const Text('Add text'),
          ),
          const SizedBox(height: 6),
          Text('Uses a built-in bitmap font (ASCII). The image models cannot render reliable typography.',
              style: t.textTheme.bodySmall?.copyWith(color: t.colorScheme.onSurfaceVariant)),
        ]),
      );

  Widget _blendPanel(ThemeData t) => Glass(
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          OutlinedButton.icon(
            onPressed: () async {
              final file = await FilePicker.pickFile(type: FileType.image);
              if (file == null) return;
              final b = await file.readAsBytes();
              if (mounted) setState(() => _blendImage = b);
            },
            icon: const Icon(Icons.layers_outlined),
            label: Text(_blendImage == null ? 'Choose image to blend' : 'Change blend image'),
          ),
          if (_blendImage != null) ...[
            const SizedBox(height: 8),
            LabeledSlider(
              label: 'Opacity',
              value: _blendOpacity,
              min: 0,
              max: 1,
              format: (v) => '${(v * 100).round()}%',
              onChanged: (v) => setState(() => _blendOpacity = v),
            ),
            FilledButton(
              onPressed: () {
                final other = _blendImage!, o = _blendOpacity;
                _local((b) => ops.ImageOps.blend(b, other, o));
              },
              child: const Text('Blend'),
            ),
          ],
        ]),
      );
}

/// Approximate GPU preview of [ops.Adjustments] (exposure, contrast, brightness, saturation, warmth).
List<double> previewMatrix(ops.Adjustments a) {
  final e = math.pow(2, a.exposure).toDouble();
  final c = 1 + a.contrast;
  final b = 255 * a.brightness * 0.5;
  final s = 1 + a.saturation;
  const lr = 0.299, lg = 0.587, lb = 0.114;
  final wr = 1 + a.warmth * 0.12, wb = 1 - a.warmth * 0.12;
  // Combined linear map: out = W * S * (C * E * x + offset)
  final k = c * e;
  final off = 128 * (1 - c) + b;
  final sr = (1 - s) * lr, sg = (1 - s) * lg, sb = (1 - s) * lb;
  final m = <List<double>>[
    [sr + s, sg, sb],
    [sr, sg + s, sb],
    [sr, sg, sb + s],
  ];
  final rows = <double>[];
  final w = [wr, 1.0, wb];
  for (var i = 0; i < 3; i++) {
    final row = m[i];
    rows.addAll([w[i] * row[0] * k, w[i] * row[1] * k, w[i] * row[2] * k, 0, w[i] * (row[0] + row[1] + row[2]) * off]);
  }
  rows.addAll([0, 0, 0, 1, 0]);
  return rows;
}
