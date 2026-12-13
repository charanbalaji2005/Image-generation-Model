import 'package:acige_ondevice/acige_ondevice.dart';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'api_client.dart';

enum ConnectionStatus { unknown, connecting, online, unpaired, offline }

/// Persistent user settings plus the live server connection.
class SettingsStore extends ChangeNotifier {
  SettingsStore(this._prefs) {
    serverUrl = _prefs.getString('server_url') ?? (kIsWeb ? 'http://127.0.0.1:8765' : 'http://192.168.1.10:8765');
    _token = _prefs.getString('token');
    themeMode = ThemeMode.values[_prefs.getInt('theme_mode') ?? ThemeMode.system.index];
    haptics = _prefs.getBool('haptics') ?? true;
    stripMetadataOnExport = _prefs.getBool('strip_metadata') ?? true;
    defaultMode = _prefs.getString('default_mode') ?? 'balanced';
    engine = OnDeviceEngine.supported ? (_prefs.getString('engine') ?? 'phone') : 'server';
    mobileBackend = _prefs.getString('mobile_backend') ?? 'auto';
    _rebuildClient();
  }

  static Future<SettingsStore> load() async => SettingsStore(await SharedPreferences.getInstance());

  final SharedPreferences _prefs;
  late String serverUrl;
  String? _token;
  late ThemeMode themeMode;
  late bool haptics;
  late bool stripMetadataOnExport;
  late String defaultMode;

  /// 'phone' (on-device model) or 'server' (ACIGE server on the LAN).
  late String engine;

  /// 'auto', 'nnapi', or 'cpu' for on-device ONNX Runtime execution.
  late String mobileBackend;
  OnDeviceStatus? device;
  late ApiClient api;

  ConnectionStatus status = ConnectionStatus.unknown;
  String statusMessage = '';
  Map<String, dynamic>? system;

  bool get paired => _token != null;

  bool get onPhone => engine == 'phone' && OnDeviceEngine.supported;

  Future<void> setEngine(String v) async {
    engine = v;
    await _prefs.setString('engine', v);
    notifyListeners();
    if (v == 'phone') await refreshDevice();
  }

  Future<void> setMobileBackend(String v) async {
    mobileBackend = v;
    await _prefs.setString('mobile_backend', v);
    notifyListeners();
    await refreshDevice();
  }

  /// Reads the on-device model pack and hardware probe status. Never throws.
  Future<void> refreshDevice() async {
    if (!OnDeviceEngine.supported) return;
    try {
      device = await OnDeviceEngine.instance.status(backend: mobileBackend);
    } catch (_) {
      device = null;
    }
    notifyListeners();
  }

  void _rebuildClient() {
    api = ApiClient(baseUrl: serverUrl, token: _token);
  }

  Future<void> setServerUrl(String url) async {
    serverUrl = url.trim();
    await _prefs.setString('server_url', serverUrl);
    _rebuildClient();
    notifyListeners();
  }

  Future<void> setThemeMode(ThemeMode m) async {
    themeMode = m;
    await _prefs.setInt('theme_mode', m.index);
    notifyListeners();
  }

  Future<void> setHaptics(bool v) async {
    haptics = v;
    await _prefs.setBool('haptics', v);
    notifyListeners();
  }

  Future<void> setStripMetadata(bool v) async {
    stripMetadataOnExport = v;
    await _prefs.setBool('strip_metadata', v);
    notifyListeners();
  }

  Future<void> setDefaultMode(String v) async {
    defaultMode = v;
    await _prefs.setString('default_mode', v);
    notifyListeners();
  }

  void tap() {
    if (haptics) HapticFeedback.selectionClick();
  }

  void impact() {
    if (haptics) HapticFeedback.mediumImpact();
  }

  /// Checks reachability and pairing. Never throws.
  Future<void> refreshConnection() async {
    status = ConnectionStatus.connecting;
    notifyListeners();
    try {
      await api.health();
      if (!paired) {
        status = ConnectionStatus.unpaired;
        statusMessage = 'Server found. Enter the pairing code shown in its console.';
      } else {
        system = await api.system();
        status = ConnectionStatus.online;
        statusMessage = '${system?['gpu_name'] ?? 'CPU only'}';
      }
    } on ApiException catch (e) {
      if (e.unauthorized) {
        await _setToken(null);
        status = ConnectionStatus.unpaired;
      } else {
        status = ConnectionStatus.offline;
      }
      statusMessage = e.message;
    } catch (e) {
      status = ConnectionStatus.offline;
      statusMessage = 'Cannot reach $serverUrl';
    }
    notifyListeners();
  }

  Future<void> pair(String code, String deviceName) async {
    final token = await api.pair(code, deviceName);
    await _setToken(token);
    await refreshConnection();
  }

  Future<void> unpair() async {
    await _setToken(null);
    status = ConnectionStatus.unpaired;
    notifyListeners();
  }

  Future<void> _setToken(String? t) async {
    _token = t;
    if (t == null) {
      await _prefs.remove('token');
    } else {
      await _prefs.setString('token', t);
    }
    api.token = t;
  }
}
