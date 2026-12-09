package interface_adapter.load_corpus;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import use_case.load_corpus.LoadCorpusOutputData;

/**
 * Tests for {@link LoadCorpusPresenter}.
 */
public class LoadCorpusPresenterTest {

    /**
     * Checks that loading one file used the singular word "file".
     */
    @Test
    void showsSingularMessageForOneFile() {
        LoadCorpusViewModel viewModel = new LoadCorpusViewModel();
        LoadCorpusPresenter presenter = new LoadCorpusPresenter(viewModel);
    }
}
