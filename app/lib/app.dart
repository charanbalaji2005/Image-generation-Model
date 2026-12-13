import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';

import 'core/app_state.dart';
import 'core/settings_store.dart';
import 'screens/create_screen.dart';
import 'screens/edit_screen.dart';
import 'screens/gallery_screen.dart';
import 'screens/settings_screen.dart';
import 'theme/app_theme.dart';
import 'theme/glass.dart';

class AcigeApp extends StatelessWidget {
  const AcigeApp({super.key});

  @override
  Widget build(BuildContext context) {
    final mode = context.select<SettingsStore, ThemeMode>((s) => s.themeMode);
    return MaterialApp(
      title: 'ACIGE Studio',
      debugShowCheckedModeBanner: false,
      theme: AppTheme.light(),
      darkTheme: AppTheme.dark(),
      themeMode: mode,
      home: const AppShell(),
    );
  }
}

class AppShell extends StatefulWidget {
  const AppShell({super.key});

  @override
  State<AppShell> createState() => _AppShellState();
}

class _AppShellState extends State<AppShell> with WidgetsBindingObserver {
  static const _destinations = [
    (Icons.auto_awesome_outlined, Icons.auto_awesome, 'Create'),
    (Icons.tune_outlined, Icons.tune, 'Edit'),
    (Icons.photo_library_outlined, Icons.photo_library, 'Gallery'),
    (Icons.settings_outlined, Icons.settings, 'Settings'),
  ];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      final s = context.read<SettingsStore>();
      s.refreshDevice();
      s.refreshConnection();
    });
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      final s = context.read<SettingsStore>();
      s.refreshDevice();
      s.refreshConnection();
    }
  }

  @override
  Widget build(BuildContext context) {
    final app = context.watch<AppState>();
    final settings = context.read<SettingsStore>();
    final dark = Theme.of(context).brightness == Brightness.dark;
    final wide = MediaQuery.sizeOf(context).width >= 840;
    SystemChrome.setSystemUIOverlayStyle(SystemUiOverlayStyle(
      statusBarColor: Colors.transparent,
      systemNavigationBarColor: Colors.transparent,
      statusBarIconBrightness: dark ? Brightness.light : Brightness.dark,
      systemNavigationBarIconBrightness: dark ? Brightness.light : Brightness.dark,
    ));
    void select(int i) {
      settings.tap();
      app.go(i);
    }

    final pages = IndexedStack(
      index: app.navIndex,
      children: const [CreateScreen(), EditScreen(), GalleryScreen(), SettingsScreen()],
    );

    if (wide) {
      return Scaffold(
        body: AmbientBackground(
          child: Row(children: [
            SafeArea(
              child: NavigationRail(
                selectedIndex: app.navIndex,
                onDestinationSelected: select,
                labelType: NavigationRailLabelType.all,
                leading: Padding(
                  padding: const EdgeInsets.symmetric(vertical: 16),
                  child: Text('ACIGE', style: Theme.of(context).textTheme.labelLarge?.copyWith(letterSpacing: 2)),
                ),
                destinations: [
                  for (final d in _destinations)
                    NavigationRailDestination(icon: Icon(d.$1), selectedIcon: Icon(d.$2), label: Text(d.$3)),
                ],
              ),
            ),
            const VerticalDivider(width: 1),
            Expanded(child: pages),
          ]),
        ),
      );
    }
    return Scaffold(
      extendBody: true,
      body: AmbientBackground(child: pages),
      bottomNavigationBar: Padding(
        padding: EdgeInsets.fromLTRB(12, 0, 12, 8 + MediaQuery.paddingOf(context).bottom * 0.5),
        child: Glass(
          radius: 30,
          strong: true,
          padding: EdgeInsets.zero,
          child: MediaQuery.removePadding(
            context: context,
            removeBottom: true,
            child: NavigationBar(
              selectedIndex: app.navIndex,
              onDestinationSelected: select,
              labelBehavior: NavigationDestinationLabelBehavior.alwaysShow,
              destinations: [
                for (final d in _destinations)
                  NavigationDestination(icon: Icon(d.$1), selectedIcon: Icon(d.$2), label: d.$3),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
