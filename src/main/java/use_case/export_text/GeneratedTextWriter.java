package use_case.export_text;

import java.io.IOException;

/** Saves a snapshot of the generated text displayed to the user. */
public interface GeneratedTextWriter {

    /**
     * Writes the displayed text in UTF-8, preserving whitespace and line breaks.
     * An existing file may be replaced only when the destination carries the user's approval.
     *
     * @param destination the selected file and whether the user approved replacing it
     * @param displayedText the exact contents of the generated text area
     * @throws IOException if the path is already in use and replacement was not approved,
     *                     or if the text cannot be saved
     */
    void write(ExportDestination destination, String displayedText) throws IOException;
}
