// Applies the platform settings ACIGE Studio needs after `flutter create .` has
// generated the platform folders. Safe to run more than once.
//
//   dart run tool/patch_platforms.dart
//
// * Android: INTERNET permission, cleartext HTTP for the local-network server,
//   legacy storage permission for saving to Photos on Android 9 and older,
//   app label, .onnx stored uncompressed (bundled on-device model), 4 GB Gradle heap.
// * macOS: outgoing network entitlement (sandbox) and user-selected file access.
import 'dart:io';

void main() {
  var changed = 0;
  changed += _android();
  changed += _macos('macos/Runner/DebugProfile.entitlements');
  changed += _macos('macos/Runner/Release.entitlements');
  stdout.writeln(changed == 0 ? 'Nothing to change.' : 'Patched $changed file(s).');
}

int _android() {
  final f = File('android/app/src/main/AndroidManifest.xml');
  if (!f.existsSync()) {
    stdout.writeln('No Android project found (run: flutter create --platforms=android .)');
    return 0;
  }
  var s = f.readAsStringSync();
  final before = s;
  const perms = [
    '<uses-permission android:name="android.permission.INTERNET"/>',
    '<uses-permission android:name="android.permission.WRITE_EXTERNAL_STORAGE" android:maxSdkVersion="29"/>',
  ];
  for (final p in perms) {
    final name = RegExp(r'android:name="([^"]+)"').firstMatch(p)!.group(1)!;
    if (!s.contains(name)) {
      s = s.replaceFirst(RegExp(r'<application'), '$p\n    <application');
    }
  }
  if (!s.contains('usesCleartextTraffic')) {
    s = s.replaceFirst('<application', '<application\n        android:usesCleartextTraffic="true"');
  }
  s = s.replaceFirst(RegExp(r'android:label="[^"]*"'), 'android:label="ACIGE Studio"');
  var changed = 0;
  if (s != before) {
    f.writeAsStringSync(s);
    stdout.writeln('Updated ${f.path}');
    changed++;
  }
  changed += _androidGradle();
  return changed;
}

/// The bundled on-device model pack (~1.1 GB of .onnx in the acige_ondevice plugin's assets)
/// must be stored uncompressed in the APK so the engine can memory-map it straight from the APK
/// (no extraction, no second copy on the phone). Packaging it also needs a larger Gradle heap.
int _androidGradle() {
  var changed = 0;
  final g = File('android/app/build.gradle.kts');
  if (g.existsSync()) {
    var s = g.readAsStringSync();
    if (!s.contains('noCompress')) {
      s = s.replaceFirst(
        RegExp(r'android \{\r?\n'),
        'android {\n'
        '    // On-device model pack: keep .onnx stored so it is memory-mapped from the APK.\n'
        '    androidResources {\n'
        '        noCompress += listOf("onnx")\n'
        '    }\n\n',
      );
      g.writeAsStringSync(s);
      stdout.writeln('Updated ${g.path}');
      changed++;
    }
  }
  final p = File('android/gradle.properties');
  if (p.existsSync()) {
    var s = p.readAsStringSync();
    final patched = s.replaceFirst(RegExp(r'-Xmx\d+[GgMm]'), '-Xmx4G');
    if (patched != s) {
      p.writeAsStringSync(patched);
      stdout.writeln('Updated ${p.path}');
      changed++;
    }
  }
  return changed;
}

int _macos(String path) {
  final f = File(path);
  if (!f.existsSync()) return 0;
  var s = f.readAsStringSync();
  final before = s;
  const keys = {
    'com.apple.security.network.client': '<true/>',
    'com.apple.security.files.user-selected.read-write': '<true/>',
  };
  keys.forEach((k, v) {
    if (!s.contains(k)) {
      s = s.replaceFirst('</dict>', '\t<key>$k</key>\n\t$v\n</dict>');
    }
  });
  if (s != before) {
    f.writeAsStringSync(s);
    stdout.writeln('Updated $path');
    return 1;
  }
  return 0;
}
