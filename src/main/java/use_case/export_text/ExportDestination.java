package use_case.export_text;

import java.nio.file.Path;

/** A path selected for export and the user's decision about overwriting it. */
public record ExportDestination(Path path, boolean overwriteApproved) {
    public static ExportDestination newFile(Path path) {
        return new ExportDestination(path, false);
    }

    public static ExportDestination confirmedOverwrite(Path path) {
        return new ExportDestination(path, true);
    }
}