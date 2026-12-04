package data_access;

import org.junit.jupiter.api.Test;
import use_case.export_text.ExportDestination;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;


/**
 * Checks the UTF-8 contents of local exports and the files left in the destination
 * directory after a failed write or a competing save.
 */
class LocalGeneratedTextWriterTest {
    @TempDir
    Path directory;

    private final LocalGeneratedTextWriter writer = new LocalGeneratedTextWriter();

    @Test
    void preservesUnicodeWhitespaceAndLineBreaks() throws IOException {
        String displayedText = "  There’s the rub.\r\n\n雪 🌙\t  ";
        Path destination = directory.resolve("continuation.txt");

        writer.write(ExportDestination.newFile(destination), displayedText);

        assertEquals(displayedText, Files.readString(destination, StandardCharsets.UTF_8));
    }

    @Test
    void reportsFailureWhenDestinationIsADirectory() {
        assertThrows(IOException.class, () -> writer.write(ExportDestination.confirmedOverwrite(directory), "To be"));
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

        ExportDestination selection = existingFile
                ? ExportDestination.confirmedOverwrite(destination) : ExportDestination.newFile(destination);
        assertThrows(IOException.class, () -> failingWriter.write(selection, "New export"));

        try (var entries = Files.list(directory)) {
            assertEquals(existingFile ? 1L : 0L, entries.count());
        }
        if (existingFile) {
            assertEquals(original, Files.readString(destination));
        }
    }

    @Test
    void newFileThatAppearsDuringExportIsPreserved() throws IOException {
        Path target = directory.resolve("continuation.txt");
        ExportDestination selection = ExportDestination.newFile(target);
        LocalGeneratedTextWriter competingWriter = new LocalGeneratedTextWriter((stagingFile, text) -> {
            Files.writeString(stagingFile, text);
            Files.writeString(target, "Other window's export", StandardOpenOption.CREATE_NEW);
        });

        assertThrows(FileAlreadyExistsException.class, () -> competingWriter.write(selection, "My export"));
        assertEquals("Other window's export", Files.readString(target));
        try (var entries = Files.list(directory)) {
            assertEquals(1L, entries.count());
        }
    }

    @Test
    void successfulOverwriteReplacesAllPreviousText() throws IOException {
        Path destination = directory.resolve("continuation.txt");
        Files.writeString(destination, "A longer previous export");

        writer.write(ExportDestination.confirmedOverwrite(destination), "New");

        assertEquals("New", Files.readString(destination));
    }
}
