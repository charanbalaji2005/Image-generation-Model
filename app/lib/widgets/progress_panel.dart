import 'package:flutter/material.dart';

import '../core/catalog.dart';
import '../core/job_controller.dart';
import '../theme/glass.dart';

String fmtDuration(Duration d) {
  final m = d.inMinutes, s = d.inSeconds % 60;
  return m > 0 ? '${m}m ${s.toString().padLeft(2, '0')}s' : '${s}s';
}

/// Live job progress. Every number shown comes from a server event or the local clock.
class ProgressPanel extends StatelessWidget {
  const ProgressPanel({super.key, required this.job});

  final JobController job;

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context);
    final muted = t.colorScheme.onSurfaceVariant;
    return ListenableBuilder(
      listenable: job,
      builder: (context, _) {
        final hasSteps = job.total > 0;
        final frac = hasSteps ? job.step / job.total : null;
        return Glass(
          strong: true,
          padding: const EdgeInsets.all(18),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Row(children: [
              const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2)),
              const SizedBox(width: 12),
              Expanded(
                child: AnimatedSwitcher(
                  duration: const Duration(milliseconds: 250),
                  child: Text(job.stageLabel.isEmpty ? 'Starting' : job.stageLabel,
                      key: ValueKey(job.stageLabel), style: t.textTheme.titleMedium),
                ),
              ),
              TextButton(onPressed: job.cancel, child: const Text('Cancel')),
            ]),
            if (job.message.isNotEmpty) ...[
              const SizedBox(height: 4),
              Text(job.message, style: t.textTheme.bodySmall?.copyWith(color: muted), maxLines: 2),
            ],
            const SizedBox(height: 14),
            ClipRRect(
              borderRadius: BorderRadius.circular(8),
              child: LinearProgressIndicator(value: frac, minHeight: 6),
            ),
            const SizedBox(height: 12),
            Wrap(spacing: 18, runSpacing: 6, children: [
              if (hasSteps) _Stat('Step', '${job.step} / ${job.total}'),
              _Stat('Elapsed', fmtDuration(job.elapsed)),
              if (job.stageEta != null && hasSteps) _Stat('Stage remaining', '~${job.stageEta!.toStringAsFixed(0)}s'),
              if (job.activeModel != null) _Stat('Model', modelName(job.activeModel!)),
              if (job.vramGb != null) _Stat('VRAM', '${job.vramGb!.toStringAsFixed(2)} GB'),
            ]),
            if (job.preview != null) ...[
              const SizedBox(height: 14),
              ClipRRect(
                borderRadius: BorderRadius.circular(16),
                child: Stack(children: [
                  Image.memory(job.preview!, gaplessPlayback: true, height: 160, fit: BoxFit.cover),
                  Positioned(
                    left: 8,
                    bottom: 8,
                    child: Glass(
                      radius: 10,
                      blur: 8,
                      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                      child: Text('approximate latent preview', style: t.textTheme.labelSmall),
                    ),
                  ),
                ]),
              ),
            ],
          ]),
        );
      },
    );
  }
}

class _Stat extends StatelessWidget {
  const _Stat(this.label, this.value);

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context);
    return Column(crossAxisAlignment: CrossAxisAlignment.start, mainAxisSize: MainAxisSize.min, children: [
      Text(label, style: t.textTheme.labelSmall?.copyWith(color: t.colorScheme.onSurfaceVariant)),
      Text(value, style: t.textTheme.labelLarge),
    ]);
  }
}
