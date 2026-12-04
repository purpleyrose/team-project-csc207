package data_access;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LocalGeneratedTextWriterTest {
    @TempDir
    Path directory;

    private final LocalGeneratedTextWriter writer = new LocalGeneratedTextWriter();

    @Test
    void preservesUnicodeWhitespaceAndLineBreaks() throws IOException {
        String displayedText = "  There’s the rub.\r\n\n雪 🌙\t  ";
        Path destination = directory.resolve("continuation.txt");

        writer.write(destination, displayedText);

        assertEquals(displayedText, Files.readString(destination, StandardCharsets.UTF_8));
    }

    @Test
    void reportsFailureWhenDestinationIsADirectory() {
        assertThrows(IOException.class, () -> writer.write(directory, "To be"));
    }
}
