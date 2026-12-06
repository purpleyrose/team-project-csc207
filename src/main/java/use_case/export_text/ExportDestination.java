package use_case.export_text;

import java.nio.file.Path;

/**
 * A path selected for text export and the user's decision about replacing an existing file.
 *
 * @param path the selected file path
 * @param overwriteApproved whether the user explicitly approved replacing the file at this path
 */
public record ExportDestination(Path path, boolean overwriteApproved) {
    /**
     * Selects a new file. If the name is taken before the text is saved, the export must fail.
     *
     * @param path the path selected for the new file
     * @return a destination that requires the writer to create a new file
     */
    public static ExportDestination newFile(Path path) {
        return new ExportDestination(path, false);
    }

    /**
     * Records the user's approval to replace the file at the selected path.
     *
     * @param path the path shown in the overwrite confirmation
     * @return a destination that allows the writer to replace the file
     */
    public static ExportDestination confirmedOverwrite(Path path) {
        return new ExportDestination(path, true);
    }
}
