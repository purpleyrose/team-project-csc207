package data_access;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Reads local text files for the load Corpus use case.
 */
public class LocalCorpusFileReader {

    /**
     * Reads the selected files in order and inserts a newline between them.
     * @param paths
     * @return
     * @throws IOException
     */
    public String readFiles(List<Path> paths) throws IOException{
        List<String> fileTexts = new ArrayList<>();

        for (Path path : paths) {
            fileTexts.add(Files.readString(path));
        }

        String combinedText = "";
        for (int i = 0; i < fileTexts.size(); i++) {
            if(i > 0){
                combinedText += "\n";
            }
            combinedText += fileTexts.get(i);
        }
        return combinedText;
    }
}
