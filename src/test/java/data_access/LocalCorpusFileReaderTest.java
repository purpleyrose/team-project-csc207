package data_access;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * Test {@link LocalCorpusFileReader} combines text from local files.
 */
public class LocalCorpusFileReaderTest {

    /**
     * Verifies that reader preserves the order of the selected files and
     * insert a new line between their contents.
     *
     * @throws IOException if either sample file cannot be read
     */
    @Test
    void combinesTwoFilesInOrder() throws IOException {
        Path firstFile = Paths.get("src/test/resources/first.txt");
        Path secondFile = Paths.get("src/test/resources/second.txt");

        LocalCorpusFileReader reader = new LocalCorpusFileReader();
        String result = reader.readFiles(List.of(firstFile, secondFile));

        assertEquals("Hello\nWorld", result);
    }

    /**
     * Checks that the reader throws an exception when a file is missing.
     */
    @Test
    void throwsExceptionWhenFileIsMissing() {
        Path missingFile = Paths.get("src/test/resources/does-not-exist.txt");
        LocalCorpusFileReader reader = new LocalCorpusFileReader();

        assertThrows(IOException.class,
                () -> reader.readFiles(List.of(missingFile)));
    }

}
