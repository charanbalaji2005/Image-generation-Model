import 'package:flutter/cupertino.dart' show CupertinoPageTransitionsBuilder;
import 'package:flutter/material.dart';

/// Monochrome premium theme. Images supply the colour; the interface stays black and white.
class AppTheme {
  static const radius = 22.0;

  static ThemeData light() => _build(Brightness.light);
  static ThemeData dark() => _build(Brightness.dark);

  static ThemeData _build(Brightness b) {
    final dark = b == Brightness.dark;
    final fg = dark ? const Color(0xFFF4F4F2) : const Color(0xFF0B0B0C);
    final bg = dark ? const Color(0xFF000000) : const Color(0xFFF6F6F4);
    final surface = dark ? const Color(0xFF0E0E10) : const Color(0xFFFFFFFF);
    final muted = dark ? const Color(0xFF8A8A8E) : const Color(0xFF6B6B70);
    final scheme = ColorScheme(
      brightness: b,
      primary: fg,
      onPrimary: bg,
      secondary: muted,
      onSecondary: bg,
      error: dark ? const Color(0xFFFF6B6B) : const Color(0xFFB3261E),
      onError: Colors.white,
      surface: surface,
      onSurface: fg,
      onSurfaceVariant: muted,
      outline: fg.withValues(alpha: 0.14),
      outlineVariant: fg.withValues(alpha: 0.08),
      surfaceContainerLowest: bg,
      surfaceContainerLow: dark ? const Color(0xFF09090A) : const Color(0xFFF1F1EF),
      surfaceContainer: dark ? const Color(0xFF121214) : const Color(0xFFEDEDEA),
      surfaceContainerHigh: dark ? const Color(0xFF18181B) : const Color(0xFFE7E7E4),
      surfaceContainerHighest: dark ? const Color(0xFF1F1F23) : const Color(0xFFE0E0DD),
    );
    final base = ThemeData(useMaterial3: true, colorScheme: scheme, brightness: b);
    final text = base.textTheme.apply(bodyColor: fg, displayColor: fg).copyWith(
          headlineSmall: base.textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w600, letterSpacing: -0.4),
          titleLarge: base.textTheme.titleLarge?.copyWith(fontWeight: FontWeight.w600, letterSpacing: -0.3),
          titleMedium: base.textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600, letterSpacing: -0.1),
          labelLarge: base.textTheme.labelLarge?.copyWith(fontWeight: FontWeight.w600, letterSpacing: 0.1),
        );
    final shape = RoundedRectangleBorder(borderRadius: BorderRadius.circular(radius));
    return base.copyWith(
      scaffoldBackgroundColor: bg,
      textTheme: text,
      splashFactory: InkSparkle.splashFactory,
      appBarTheme: AppBarThemeData(
        backgroundColor: Colors.transparent,
        surfaceTintColor: Colors.transparent,
        elevation: 0,
        centerTitle: false,
        foregroundColor: fg,
        titleTextStyle: text.titleLarge,
      ),
      navigationBarTheme: NavigationBarThemeData(
        backgroundColor: Colors.transparent,
        surfaceTintColor: Colors.transparent,
        indicatorColor: fg.withValues(alpha: 0.10),
        elevation: 0,
        height: 68,
        labelTextStyle: WidgetStatePropertyAll(text.labelSmall?.copyWith(fontWeight: FontWeight.w600)),
      ),
      navigationRailTheme: NavigationRailThemeData(
        backgroundColor: Colors.transparent,
        indicatorColor: fg.withValues(alpha: 0.10),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          backgroundColor: fg,
          foregroundColor: bg,
          minimumSize: const Size(48, 52),
          shape: shape,
          textStyle: text.labelLarge,
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: fg,
          minimumSize: const Size(48, 48),
          side: BorderSide(color: fg.withValues(alpha: 0.18)),
          shape: shape,
        ),
      ),
      textButtonTheme: TextButtonThemeData(style: TextButton.styleFrom(foregroundColor: fg)),
      chipTheme: ChipThemeData(
        backgroundColor: fg.withValues(alpha: 0.04),
        selectedColor: fg,
        labelStyle: text.labelMedium?.copyWith(color: fg),
        secondaryLabelStyle: text.labelMedium?.copyWith(color: bg),
        side: BorderSide(color: fg.withValues(alpha: 0.10)),
        shape: const StadiumBorder(),
        showCheckmark: false,
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
      ),
      inputDecorationTheme: InputDecorationThemeData(
        filled: true,
        fillColor: fg.withValues(alpha: 0.04),
        hintStyle: TextStyle(color: muted),
        border: OutlineInputBorder(borderRadius: BorderRadius.circular(radius), borderSide: BorderSide.none),
        enabledBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(radius), borderSide: BorderSide(color: fg.withValues(alpha: 0.06))),
        focusedBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(radius), borderSide: BorderSide(color: fg.withValues(alpha: 0.35))),
        contentPadding: const EdgeInsets.symmetric(horizontal: 18, vertical: 16),
      ),
      sliderTheme: SliderThemeData(
        activeTrackColor: fg,
        inactiveTrackColor: fg.withValues(alpha: 0.12),
        thumbColor: fg,
        overlayColor: fg.withValues(alpha: 0.08),
        trackHeight: 3,
      ),
      switchTheme: SwitchThemeData(
        thumbColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? bg : muted),
        trackColor: WidgetStateProperty.resolveWith(
            (s) => s.contains(WidgetState.selected) ? fg : fg.withValues(alpha: 0.10)),
        trackOutlineColor: const WidgetStatePropertyAll(Colors.transparent),
      ),
      progressIndicatorTheme: ProgressIndicatorThemeData(color: fg, linearTrackColor: fg.withValues(alpha: 0.10)),
      dividerTheme: DividerThemeData(color: fg.withValues(alpha: 0.08), thickness: 1, space: 1),
      snackBarTheme: SnackBarThemeData(
        behavior: SnackBarBehavior.floating,
        backgroundColor: fg,
        contentTextStyle: TextStyle(color: bg),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
      ),
      bottomSheetTheme: BottomSheetThemeData(
        backgroundColor: surface,
        surfaceTintColor: Colors.transparent,
        shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(28))),
        showDragHandle: true,
      ),
      dialogTheme: DialogThemeData(
        backgroundColor: surface,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(28)),
      ),
      pageTransitionsTheme: const PageTransitionsTheme(builders: {
        TargetPlatform.android: FadeForwardsPageTransitionsBuilder(),
        TargetPlatform.windows: FadeForwardsPageTransitionsBuilder(),
        TargetPlatform.linux: FadeForwardsPageTransitionsBuilder(),
        TargetPlatform.macOS: CupertinoPageTransitionsBuilder(),
        TargetPlatform.iOS: CupertinoPageTransitionsBuilder(),
      }),
    );
  }
}
