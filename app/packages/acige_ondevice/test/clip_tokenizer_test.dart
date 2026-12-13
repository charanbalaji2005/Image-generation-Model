import 'dart:convert';
import 'dart:io';

import 'package:acige_ondevice/acige_ondevice.dart';
import 'package:flutter_test/flutter_test.dart';

/// clip_fixture.json holds ids produced by Hugging Face's CLIPTokenizer for the SD 1.5 tokenizer.
void main() {
  final tok = ClipTokenizer.fromFiles(
    File('assets/clip/vocab.json').readAsStringSync(),
    File('assets/clip/merges.txt').readAsStringSync(),
  );
  final cases = (jsonDecode(File('test/clip_fixture.json').readAsStringSync()) as List).cast<Map>();

  for (final c in cases) {
    final prompt = c['prompt'] as String;
    test('matches CLIPTokenizer: "${prompt.length > 40 ? '${prompt.substring(0, 40)}...' : prompt}"', () {
      expect(tok.encode(prompt), (c['ids'] as List).cast<int>());
    });
  }

  test('always 77 ids, start and end tokens', () {
    final ids = tok.encode('a photo of a cat');
    expect(ids.length, 77);
    expect(ids.first, ClipTokenizer.bos);
    expect(ids.contains(ClipTokenizer.eos), isTrue);
  });
}
