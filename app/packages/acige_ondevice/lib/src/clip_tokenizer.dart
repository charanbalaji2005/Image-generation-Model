import 'dart:convert';

/// The CLIP byte-level BPE tokenizer used by Stable Diffusion 1.5 (openai/clip-vit-large-patch14),
/// matching Hugging Face's `CLIPTokenizer` output for the prompts people type.
class ClipTokenizer {
  ClipTokenizer._(this._encoder, this._ranks);

  /// [vocabJson] is vocab.json, [merges] is merges.txt, both from the SD 1.5 tokenizer folder.
  factory ClipTokenizer.fromFiles(String vocabJson, String merges) {
    final vocab = (jsonDecode(vocabJson) as Map).map((k, v) => MapEntry(k as String, (v as num).toInt()));
    // Same slice as CLIPTokenizer: skip the "#version" line, keep 49152 - 256 - 2 merges.
    final lines = merges.trim().split('\n');
    final ranks = <String, int>{};
    final end = lines.length < _mergeCount + 1 ? lines.length : _mergeCount + 1;
    for (var i = 1; i < end; i++) {
      ranks[lines[i].trim()] = i - 1;
    }
    return ClipTokenizer._(vocab, ranks);
  }

  static const bos = 49406;
  static const eos = 49407;
  static const maxLength = 77;
  static const _mergeCount = 49152 - 256 - 2;

  final Map<String, int> _encoder;
  final Map<String, int> _ranks;
  final Map<String, List<String>> _cache = {};

  static final _pattern = RegExp(
    r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
    unicode: true,
    caseSensitive: false,
  );
  static final Map<int, String> _byteEncoder = _bytesToUnicode();

  /// Token ids padded / truncated to 77: `<start> tokens... <end> <end>...`.
  List<int> encode(String text) {
    final ids = <int>[bos];
    for (final m in _pattern.allMatches(_normalise(text))) {
      final word = utf8.encode(m.group(0)!).map((b) => _byteEncoder[b]!).join();
      for (final piece in _bpe(word)) {
        ids.add(_encoder[piece] ?? eos);
      }
    }
    if (ids.length > maxLength - 1) ids.length = maxLength - 1;
    ids.add(eos);
    while (ids.length < maxLength) {
      ids.add(eos);
    }
    return ids;
  }

  /// Number of prompt tokens (without start/end) before truncation; > 75 means the prompt is cut.
  int countTokens(String text) {
    var n = 0;
    for (final m in _pattern.allMatches(_normalise(text))) {
      n += _bpe(utf8.encode(m.group(0)!).map((b) => _byteEncoder[b]!).join()).length;
    }
    return n;
  }

  static final _spaces = RegExp(r'\s+', unicode: true);

  /// The Hugging Face CLIP normaliser: collapse whitespace, lowercase. (It also applies NFC,
  /// which text typed on a phone keyboard already is.)
  static String _normalise(String text) => text.replaceAll(_spaces, ' ').toLowerCase();

  List<String> _bpe(String token) {
    final cached = _cache[token];
    if (cached != null) return cached;
    final chars = token.runes.map(String.fromCharCode).toList();
    var word = [...chars.sublist(0, chars.length - 1), '${chars.last}</w>'];
    while (word.length > 1) {
      var best = -1;
      var bestRank = 1 << 30;
      for (var i = 0; i < word.length - 1; i++) {
        final r = _ranks['${word[i]} ${word[i + 1]}'];
        if (r != null && r < bestRank) {
          bestRank = r;
          best = i;
        }
      }
      if (best < 0) break;
      final first = word[best], second = word[best + 1];
      final merged = <String>[];
      var i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] == first && word[i + 1] == second) {
          merged.add(first + second);
          i += 2;
        } else {
          merged.add(word[i]);
          i++;
        }
      }
      word = merged;
    }
    _cache[token] = word;
    return word;
  }

  static Map<int, String> _bytesToUnicode() {
    final bs = <int>[
      for (var i = 0x21; i <= 0x7E; i++) i,
      for (var i = 0xA1; i <= 0xAC; i++) i,
      for (var i = 0xAE; i <= 0xFF; i++) i,
    ];
    final cs = [...bs];
    var n = 0;
    for (var b = 0; b < 256; b++) {
      if (!bs.contains(b)) {
        bs.add(b);
        cs.add(256 + n);
        n++;
      }
    }
    return {for (var i = 0; i < bs.length; i++) bs[i]: String.fromCharCode(cs[i])};
  }
}
