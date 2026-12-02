package data_access;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;

import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Test {@link LocalCorpusFileReader} combines text from local files.
 */
public class LocalCorpusFileReaderTest {

    /**
     * Verifies that reader preserves the order of the selected files and
     * insert a new line between their contents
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
<<<<<<< HEAD
     * Checks that reader trows an exception when a file is missing
     */
    @Test
    void throwsExceptionWhenFileIsMissing(){
        Path missingFile = Paths.get("src/test/reources/does-not-exist.txt");
        LocalCorpusFileReader reader = new LocalCorpusFileReader();

        assertThrows(IOException.class,
                ()->reader.readFiles(List.of(missingFile)));
=======
     * Checks that a missing file cause a IOException
     */
    @Test
    void throwsExceptionWhenFileIsMissing(){
        Path missingFile = Paths.get("src/test/resources/does_not-exist.txt");
        LocalCorpusFileReader reader = new LocalCorpusFileReader();
        assertThrows(IOException.class, () -> reader.readFiles(List.of(missingFile)));
>>>>>>> origin/main
    }

}
