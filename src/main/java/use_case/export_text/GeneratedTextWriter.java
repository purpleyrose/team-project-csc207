package use_case.export_text;

import java.io.IOException;

/** Saves a snapshot of the generated text displayed to the user. */
public interface GeneratedTextWriter {

    /**
     * Writes the supplied text to the selected file in UTF-8.
     *
     * @param destination the selected file and whether the user approved replacing it
     * @param displayedText the exact contents of the generated text area
     * @throws IOException if the file cannot be written
     */
    void write(ExportDestination destination, String displayedText) throws IOException;
}
