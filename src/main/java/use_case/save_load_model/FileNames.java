package use_case.save_load_model;

import java.nio.file.Path;

/** Builds the file names and messages the Save and Load Model interactors show. */
final class FileNames {

    /** Not instantiable. */
    private FileNames() {
    }

    /**
     * Returns the file's name without its directory.
     *
     * @param path the file
     * @return its last name element, or the whole path if it has none
     */
    static String of(Path path) {
        Path name = path.getFileName();
        return name == null ? path.toString() : name.toString();
    }

    /**
     * Appends an error's message, when it has one, on a new line.
     *
     * @param summary the first line
     * @param error   the cause
     * @return the summary, followed by the error's message if present
     */
    static String withDetail(String summary, Exception error) {
        String detail = error.getMessage();
        return detail == null || detail.isBlank() ? summary : summary + "\n" + detail;
    }
}
