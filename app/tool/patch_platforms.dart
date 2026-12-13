// Applies the platform settings ACIGE Studio needs after `flutter create .` has
// generated the platform folders. Safe to run more than once.
//
//   dart run tool/patch_platforms.dart
//
// * Android: INTERNET permission, cleartext HTTP for the local-network server,
//   legacy storage permission for saving to Photos on Android 9 and older,
//   app label.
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
  if (s != before) {
    f.writeAsStringSync(s);
    stdout.writeln('Updated ${f.path}');
    return 1;
  }
  return 0;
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
