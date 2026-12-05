package use_case.load_corpus;

import data_access.InMemoryCorpusStore;
import entities.Corpus;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

public class LoadCorpusInteractorTest {
    private final Path firstFile = Paths.get("first.txt");
    private final Path secondFile = Paths.get("second.txt");
    private final Path missingFile = Paths.get("missing.txt");
    private final Path shortFile = Paths.get("short.txt");

    private final InMemoryCorpusStore store = new InMemoryCorpusStore();
    private final FakePresenter presenter = new FakePresenter();
    private final LoadCorpusInteractor interactor = new LoadCorpusInteractor(new FakeReader(), store, presenter, 20);

    /**
     * Checks that two files can meet the minimum length together.
     */
    @Test
    void savesCorpusWhenCombinedTextIsLongEnough(){
        interactor.execute(new LoadCorpusInputData(List.of(firstFile, secondFile)));

        assertEquals("First corpus\nSecond corpus", store.getCorpus().getFullText());
        assertEquals(2, presenter.outputData.getFileCount());
        assertEquals(26, presenter.outputData.getTextLength());
    }

    /**
     * Checks that a short file leaves the previous corpus in place.
     */
    @Test
    void keepsPreviousCorpusWhenTextIsTooShort(){
        interactor.execute(new LoadCorpusInputData(List.of(firstFile, secondFile)));
        Corpus previousCorpus = store.getCorpus();

        interactor.execute(new LoadCorpusInputData(List.of(shortFile)));

        assertEquals(previousCorpus, store.getCorpus());
        assertEquals("The corpus must contain nonblank text and be at least 20 characters long.", presenter.error);
    }

    /**
     * Checks that a read error leaves the previous corpus in place.
     */
    @Test
    void keepsPreviousCorpusWhenAFileCannotBeRead(){
        interactor.execute(new LoadCorpusInputData(List.of(firstFile, secondFile)));
        Corpus previousCorpus = store.getCorpus();

        interactor.execute(new LoadCorpusInputData(List.of(firstFile, missingFile)));

        assertEquals(previousCorpus, store.getCorpus());
        assertEquals("Could not read missing.txt.", presenter.error);
    }

    private class FakeReader implements CorpusFileReader{

        @Override
        public String readFile(Path path) throws IOException {
            if(path.equals(firstFile)){
                return "First corpus";
            }

            if(path.equals(secondFile)){
                return "Second corpus";
            }

            if(path.equals(shortFile)){
                return "Hi";
            }

            throw new IOException("File could not be read.");
        }
    }

    private static class FakePresenter implements LoadCorpusOutputBoundary{
        private LoadCorpusOutputData outputData;
        private String error;

        @Override
        public void prepareSuccessView(LoadCorpusOutputData outputData){
            this.outputData = outputData;
        }

        @Override
        public void prepareFailView(String error){
            this.error = error;
        }
    }
}
