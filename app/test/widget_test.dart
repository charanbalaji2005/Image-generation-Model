import 'dart:convert';
import 'dart:typed_data';

import 'package:acige_studio/core/api_client.dart';
import 'package:acige_studio/core/image_ops.dart';
import 'package:acige_studio/screens/edit_screen.dart' show previewMatrix;
import 'package:acige_studio/theme/app_theme.dart';
import 'package:acige_studio/widgets/common.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:image/image.dart' as img;

Uint8List _png(int r, int g, int b) {
  final im = img.Image(width: 4, height: 4, numChannels: 4);
  img.fill(im, color: img.ColorRgba8(r, g, b, 255));
  return Uint8List.fromList(img.encodePng(im));
}

void main() {
  test('identity adjustments give an identity colour matrix', () {
    final m = previewMatrix(const Adjustments());
    const identity = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0];
    for (var i = 0; i < 20; i++) {
      expect(m[i], closeTo(identity[i].toDouble(), 1e-9));
    }
  });

  test('exact brightness adjustment and filters run off the UI thread', () async {
    final out = await ImageOps.adjust(_png(100, 100, 100), const Adjustments(brightness: 0.2));
    final px = img.decodePng(out)!.getPixel(1, 1);
    expect(px.r.toInt(), 126); // 100 + 255 * 0.2 * 0.5 = 125.5 -> 126
    final mono = img.decodePng(await ImageOps.filter(_png(255, 0, 0), ImageFilter.mono))!.getPixel(0, 0);
    expect(mono.r, mono.g);
    final (w, h) = await ImageOps.size(await ImageOps.resize(_png(1, 2, 3), 2.0));
    expect((w, h), (16, 16)); // minimum side is 16 px
  });

  test('api client maps server errors to readable exceptions', () async {
    final client = MockClient((req) async {
      if (req.url.path == '/v1/health') {
        return http.Response(jsonEncode({'ok': true, 'name': 'ACIGE'}), 200);
      }
      if (req.url.path == '/v1/pair') {
        return http.Response(jsonEncode({'detail': 'wrong or expired pairing code'}), 403);
      }
      return http.Response(jsonEncode({'error': {'code': 'model_not_installed', 'message': 'Install SD 1.5'}}), 409);
    });
    final api = ApiClient(baseUrl: '192.168.1.5', httpClient: client);
    expect(api.base.toString(), 'http://192.168.1.5:8765');
    expect((await api.health())['ok'], true);
    await expectLater(
      api.pair('123456', 'test'),
      throwsA(isA<ApiException>().having((e) => e.message, 'message', contains('pairing code'))),
    );
    await expectLater(
      api.models(),
      throwsA(isA<ApiException>().having((e) => e.code, 'code', 'model_not_installed')),
    );
  });

  testWidgets('choice pills select values in the monochrome theme', (tester) async {
    var selected = 'b';
    await tester.pumpWidget(MaterialApp(
      theme: AppTheme.light(),
      darkTheme: AppTheme.dark(),
      home: Scaffold(
        body: StatefulBuilder(
          builder: (context, setState) => ChoicePills<String>(
            values: const ['a', 'b', 'c'],
            selected: selected,
            label: (v) => v.toUpperCase(),
            onSelected: (v) => setState(() => selected = v),
          ),
        ),
      ),
    ));
    await tester.tap(find.text('C'));
    await tester.pump();
    expect(selected, 'c');
  });
}
