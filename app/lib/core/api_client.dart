import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:web_socket_channel/web_socket_channel.dart';

/// Error returned by the ACIGE server (or the network).
class ApiException implements Exception {
  ApiException(this.status, this.code, this.message);

  final int status;
  final String code;
  final String message;

  bool get unauthorized => status == 401;

  @override
  String toString() => message;
}

/// Thin client for the local ACIGE server (see server/image_engine/api/app.py).
class ApiClient {
  ApiClient({required String baseUrl, this.token, http.Client? httpClient})
      : base = _normalise(baseUrl),
        _http = httpClient ?? http.Client();

  final Uri base;
  String? token;
  final http.Client _http;

  static const _timeout = Duration(seconds: 20);

  static Uri _normalise(String url) {
    var u = url.trim();
    if (u.isEmpty) u = 'http://127.0.0.1:8765';
    if (!u.startsWith('http://') && !u.startsWith('https://')) u = 'http://$u';
    if (u.endsWith('/')) u = u.substring(0, u.length - 1);
    final parsed = Uri.parse(u);
    return parsed.hasPort ? parsed : parsed.replace(port: 8765);
  }

  Uri _u(String path, [Map<String, String>? query]) =>
      base.replace(path: '${base.path}$path', queryParameters: query);

  Map<String, String> get _auth =>
      token == null ? <String, String>{} : {'Authorization': 'Bearer $token'};

  Map<String, String> get authHeaders => _auth;

  String imageUrl(String id) => _u('/v1/images/$id').toString();

  ApiException _error(http.Response r) {
    var code = 'http_${r.statusCode}';
    var message = 'Server error ${r.statusCode}';
    try {
      final body = jsonDecode(utf8.decode(r.bodyBytes));
      if (body is Map && body['error'] is Map) {
        code = '${body['error']['code']}';
        message = '${body['error']['message']}';
      } else if (body is Map && body['detail'] != null) {
        final d = body['detail'];
        message = d is String ? d : (d is List && d.isNotEmpty ? '${(d.first as Map)['msg']}' : '$d');
      }
    } catch (_) {
      // Non-JSON error body: keep the generic message.
    }
    if (r.statusCode == 401) message = 'This device is not paired with the server. Pair it in Settings.';
    return ApiException(r.statusCode, code, message);
  }

  dynamic _decode(http.Response r) {
    if (r.statusCode < 200 || r.statusCode >= 300) throw _error(r);
    if (r.bodyBytes.isEmpty) return null;
    return jsonDecode(utf8.decode(r.bodyBytes));
  }

  Future<dynamic> getJson(String path) async {
    try {
      final r = await _http.get(_u(path), headers: _auth).timeout(_timeout);
      return _decode(r);
    } on TimeoutException {
      throw ApiException(0, 'timeout', 'The server did not respond. Is it running and reachable?');
    } on http.ClientException catch (e) {
      throw ApiException(0, 'network', 'Cannot reach the server (${e.message}).');
    }
  }

  Future<dynamic> postJson(String path, [Object? body]) async {
    try {
      final r = await _http
          .post(_u(path),
              headers: {..._auth, 'Content-Type': 'application/json'}, body: jsonEncode(body ?? <String, dynamic>{}))
          .timeout(_timeout);
      return _decode(r);
    } on TimeoutException {
      throw ApiException(0, 'timeout', 'The server did not respond.');
    } on http.ClientException catch (e) {
      throw ApiException(0, 'network', 'Cannot reach the server (${e.message}).');
    }
  }

  Future<dynamic> delete(String path) async {
    try {
      final r = await _http.delete(_u(path), headers: _auth).timeout(_timeout);
      return _decode(r);
    } on http.ClientException catch (e) {
      throw ApiException(0, 'network', 'Cannot reach the server (${e.message}).');
    }
  }

  Future<dynamic> _multipart(String path, Map<String, String> fields, Map<String, (Uint8List, String)> files) async {
    final req = http.MultipartRequest('POST', _u(path))..headers.addAll(_auth);
    req.fields.addAll(fields);
    files.forEach((field, f) => req.files.add(http.MultipartFile.fromBytes(field, f.$1, filename: f.$2)));
    try {
      final streamed = await _http.send(req).timeout(const Duration(minutes: 5));
      final r = await http.Response.fromStream(streamed);
      return _decode(r);
    } on http.ClientException catch (e) {
      throw ApiException(0, 'network', 'Upload failed (${e.message}).');
    }
  }

  // ---------------------------------------------------------------- endpoints
  Future<Map<String, dynamic>> health() async => Map<String, dynamic>.from(await getJson('/v1/health') as Map);

  Future<String> pair(String code, String deviceName) async {
    final r = await postJson('/v1/pair', {'code': code.trim(), 'device_name': deviceName}) as Map;
    return r['token'] as String;
  }

  Future<Map<String, dynamic>> system() async => Map<String, dynamic>.from(await getJson('/v1/system') as Map);

  Future<List<Map<String, dynamic>>> models() async =>
      (await getJson('/v1/models') as List).map((e) => Map<String, dynamic>.from(e as Map)).toList();

  Future<Map<String, dynamic>> modelPlan(String key) async =>
      Map<String, dynamic>.from(await getJson('/v1/models/$key/plan') as Map);

  Future<void> downloadModel(String key) => postJson('/v1/models/$key/download');
  Future<void> cancelModelDownload(String key) => postJson('/v1/models/$key/cancel');
  Future<Map<String, dynamic>> verifyModel(String key) async =>
      Map<String, dynamic>.from(await postJson('/v1/models/$key/verify') as Map);
  Future<void> deleteModel(String key) => delete('/v1/models/$key');

  Future<List<Map<String, dynamic>>> adapters() async =>
      (await getJson('/v1/adapters') as List).map((e) => Map<String, dynamic>.from(e as Map)).toList();

  Future<Map<String, dynamic>> uploadAdapter(String name, Uint8List bytes, String filename) async =>
      Map<String, dynamic>.from(await _multipart('/v1/adapters', {'name': name}, {'file': (bytes, filename)}) as Map);

  Future<void> deleteAdapter(String name) => delete('/v1/adapters/${Uri.encodeComponent(name)}');

  Future<String> uploadImage(Uint8List bytes, {String filename = 'image.png'}) async {
    final r = await _multipart('/v1/images', const {}, {'file': (bytes, filename)}) as Map;
    return r['id'] as String;
  }

  Future<Uint8List> imageBytes(String id) async {
    try {
      final r = await _http.get(_u('/v1/images/$id'), headers: _auth).timeout(const Duration(minutes: 2));
      if (r.statusCode != 200) throw _error(r);
      return r.bodyBytes;
    } on http.ClientException catch (e) {
      throw ApiException(0, 'network', 'Download failed (${e.message}).');
    }
  }

  Future<Map<String, dynamic>> imageMeta(String id) async =>
      Map<String, dynamic>.from(await getJson('/v1/images/$id/meta') as Map);

  Future<String> submitGenerate(Map<String, dynamic> request) async =>
      (await postJson('/v1/generate', request) as Map)['job_id'] as String;

  Future<String> submitEdit(Map<String, dynamic> request, Uint8List? maskPng) async {
    final files = <String, (Uint8List, String)>{};
    if (maskPng != null) files['mask'] = (maskPng, 'mask.png');
    final r = await _multipart('/v1/edit', {'request': jsonEncode(request)}, files) as Map;
    return r['job_id'] as String;
  }

  Future<String> submitCorrect(Map<String, dynamic> request, Uint8List? maskPng) async {
    final files = <String, (Uint8List, String)>{};
    if (maskPng != null) files['mask'] = (maskPng, 'mask.png');
    final r = await _multipart('/v1/correct', {'request': jsonEncode(request)}, files) as Map;
    return r['job_id'] as String;
  }

  Future<Map<String, dynamic>> parseInstruction(String instruction, bool hasMask) async =>
      Map<String, dynamic>.from(
          await postJson('/v1/instructions/parse', {'instruction': instruction, 'has_mask': hasMask}) as Map);

  Future<void> cancelJob(String jobId) => postJson('/v1/jobs/$jobId/cancel');

  Future<Map<String, dynamic>> job(String jobId) async =>
      Map<String, dynamic>.from(await getJson('/v1/jobs/$jobId') as Map);

  Future<void> feedback(String imageId, bool favourite) =>
      postJson('/v1/feedback', {'image_id': imageId, 'favourite': favourite});

  /// Real progress events for a job: WebSocket first, polling the job endpoint as a fallback.
  Stream<Map<String, dynamic>> jobEvents(String jobId) async* {
    final wsBase = base.replace(scheme: base.scheme == 'https' ? 'wss' : 'ws');
    final uri = wsBase.replace(path: '${base.path}/v1/jobs/$jobId/events', queryParameters: {'token': token ?? ''});
    WebSocketChannel? channel;
    var terminal = false;
    try {
      channel = WebSocketChannel.connect(uri);
      await channel.ready.timeout(const Duration(seconds: 8));
      await for (final msg in channel.stream) {
        final ev = Map<String, dynamic>.from(jsonDecode(msg as String) as Map);
        yield ev;
        final t = ev['type'];
        if (t == 'done' || t == 'error' || t == 'cancelled') {
          terminal = true;
          break;
        }
      }
    } catch (_) {
      // Fall through to polling.
    } finally {
      await channel?.sink.close();
    }
    if (terminal) return;
    var lastTs = 0.0;
    while (true) {
      final j = await job(jobId);
      final events = (j['events'] as List? ?? const []).cast<Map>();
      var sawTerminal = false;
      for (final e in events) {
        final ts = (e['ts'] as num?)?.toDouble() ?? 0;
        if (ts <= lastTs) continue;
        lastTs = ts;
        final ev = Map<String, dynamic>.from(e);
        if (ev['type'] == 'done' || ev['type'] == 'error' || ev['type'] == 'cancelled') sawTerminal = true;
        yield ev;
      }
      final status = j['status'];
      if (status == 'done' || status == 'error' || status == 'cancelled') {
        if (!sawTerminal) {
          final err = (j['error'] as Map?)?.cast<String, dynamic>() ?? const <String, dynamic>{};
          yield {'type': status, 'result': j['result'], ...err};
        }
        return;
      }
      await Future<void>.delayed(const Duration(milliseconds: 700));
    }
  }

  void close() => _http.close();
}
