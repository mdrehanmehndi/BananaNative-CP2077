package dev.nxnative.android;

import android.os.Environment;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

/**
 * Shared developer workspace in /sdcard/Download/BananaNativeDev/:
 * - libs/libnxhost_<titleId>.so  (hot-swapped at game launch before bundled .so)
 * - captures/<titleId>_<timestamp>.cap (+.live.png)
 * - logs/<titleId>-<timestamp>.log
 * - env.txt (merged into game environment at launch)
 */
final class DevFolder {
    static final String DIR_NAME = "BananaNativeDev";

    private DevFolder() {}

    static File root() {
        File dl = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
        return new File(dl, DIR_NAME);
    }

    static File libsDir() { return new File(root(), "libs"); }
    static File capturesDir() { return new File(root(), "captures"); }
    static File logsDir() { return new File(root(), "logs"); }
    static File envFile() { return new File(root(), "env.txt"); }

    static File libOverride(String titleId) {
        return new File(libsDir(), "libnxhost_" + titleId + ".so");
    }

    static File newCaptureFile(String titleId) {
        String ts = new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.ROOT).format(new Date());
        return new File(capturesDir(), titleId + "_" + ts + ".cap");
    }

    static File newLogFile(String titleId) {
        String ts = new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.ROOT).format(new Date());
        return new File(logsDir(), titleId + "-" + ts + ".log");
    }

    static void ensure() {
        try {
            File r = root();
            if (!r.isDirectory()) r.mkdirs();
            if (!libsDir().isDirectory()) libsDir().mkdirs();
            if (!capturesDir().isDirectory()) capturesDir().mkdirs();
            if (!logsDir().isDirectory()) logsDir().mkdirs();
            File env = envFile();
            if (!env.exists()) {
                try (FileOutputStream out = new FileOutputStream(env)) {
                    out.write("# Banana Native developer env overrides (one KEY=VALUE per line)\n".getBytes(StandardCharsets.UTF_8));
                }
            }
        } catch (IOException | SecurityException ignored) {
        }
    }
}
