package data_access;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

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

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void failedWriteLeavesDirectoryAsItWas(boolean existingFile) throws IOException {
        Path destination = directory.resolve("continuation.txt");
        String original = "My previous export\n";
        if (existingFile) {
            Files.writeString(destination, original);
        }

        LocalGeneratedTextWriter failingWriter = new LocalGeneratedTextWriter((path, text) -> {
            Files.writeString(path, "partial");
            throw new IOException("Simulated write failure");
        });

        assertThrows(IOException.class, () -> failingWriter.write(destination, "New export"));

        try (var entries = Files.list(directory)) {
            assertEquals(existingFile ? 1L : 0L, entries.count());
        }
        if (existingFile) {
            assertEquals(original, Files.readString(destination));
        }
    }

    @Test
    void successfulOverwriteReplacesAllPreviousText() throws IOException {
        Path destination = directory.resolve("continuation.txt");
        Files.writeString(destination, "A longer previous export");

        writer.write(destination, "New");

        assertEquals("New", Files.readString(destination));
    }
}
