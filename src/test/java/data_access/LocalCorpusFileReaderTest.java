package data_access;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

import static org.junit.jupiter.api.Assertions.AssertEquals;

public class LocalCorpusFileReaderTest {

    @Test
    void combinesTwoFilesInOrder() throws IOException {
        Path firstFile = Paths.get("first.txt");
        Path secondFile = Paths.get("second.txt");

        LocalCorpusFileReader reader = new LocalCorpusFileReader();
        String result = reader.readFiles(List.of(firstFile, secondFile));

        assertEquals("Hello/nWorld", result);
    }

}
