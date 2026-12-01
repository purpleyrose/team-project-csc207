package data_access;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class LocalCorpusFileReaderTest {

    @Test
    void combinesTwoFilesInOrder() throws IOException {
        Path firstFile = Paths.get("src/test/resources/first.txt");
        Path secondFile = Paths.get("src/test/resources/second.txt");

        LocalCorpusFileReader reader = new LocalCorpusFileReader();
        String result = reader.readFiles(List.of(firstFile, secondFile));

        assertEquals("Hello\nWorld", result);
    }

    /**
     * Checks that a missing file cause a IOException
     */
    @Test
    void throwsExceptionWhenFileIsMissing(){
        Path missingFile = Paths.get("src/test/resources/does_not-exist.txt");
        LocalCorpusFileReader reader = new LocalCorpusFileReader();
        assertThrows(IOException.class, () -> reader.readFiles(List.of(missingFile)));
    }

}
