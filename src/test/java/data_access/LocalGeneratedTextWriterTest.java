package data_access;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.FileSystem;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import use_case.export_text.ExportDestination;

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
    void reportsFailureWhenDestinationIsDirectory() {
        assertThrows(IOException.class,
                () -> writer.write(ExportDestination.confirmedOverwrite(directory), "To be"));
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void failedWriteLeavesDirectoryAsItWas(boolean existingFile) throws IOException {
        Path destination = directory.resolve("continuation.txt");
        String original = "My previous export\n";
        if (existingFile) {
            Files.writeString(destination, original);
        }

        ExportDestination selection = existingFile
                ? ExportDestination.confirmedOverwrite(destination)
                : ExportDestination.newFile(destination);
        // The stream can flush several buffers before encountering the unpaired surrogate.
        String malformedText = "valid text".repeat(8192) + '\uD800';
        assertThrows(IOException.class, () -> writer.write(selection, malformedText));

        try (var entries = Files.list(directory)) {
            assertEquals(existingFile ? 1L : 0L, entries.count());
        }
        if (existingFile) {
            assertEquals(original, Files.readString(destination));
        }
    }

    @Test
    void fileCreatedAfterSelectionIsPreserved() throws IOException {
        Path target = directory.resolve("continuation.txt");
        ExportDestination selection = ExportDestination.newFile(target);
        Files.writeString(target, "Other window's export");

        assertThrows(FileAlreadyExistsException.class, () -> writer.write(selection, "My export"));
        assertEquals("Other window's export", Files.readString(target));
        try (var entries = Files.list(directory)) {
            assertEquals(1L, entries.count());
        }
    }

    @Test
    void createsNewExportOnFileSystemWithoutHardLinks() throws IOException {
        try (FileSystem zip = FileSystems.newFileSystem(
                directory.resolve("exports.zip"), Map.of("create", "true"))) {
            Path target = zip.getPath("/continuation.txt");
            writer.write(ExportDestination.newFile(target), "First 🌙");
            assertThrows(FileAlreadyExistsException.class,
                    () -> writer.write(ExportDestination.newFile(target), "Second"));
            assertEquals("First 🌙", Files.readString(target));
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
