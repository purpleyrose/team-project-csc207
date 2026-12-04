package data_access;

import use_case.export_text.GeneratedTextWriter;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/** Writes generated text to a local file. */
public final class LocalGeneratedTextWriter implements GeneratedTextWriter {
    @Override
    public void write(Path destination, String displayedText) throws IOException {
        Files.writeString(destination, displayedText, StandardCharsets.UTF_8);
    }
}
