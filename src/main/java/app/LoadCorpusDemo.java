package app;

import data_access.InMemoryCorpusStore;
import data_access.LocalCorpusFileReader;
import data_access.LocalCorpusFileReader;
import interface_adapter.load_corpus.LoadCorpusController;
import interface_adapter.load_corpus.LoadCorpusPresenter;
import interface_adapter.load_corpus.LoadCorpusViewModel;
import use_case.load_corpus.LoadCorpusInteractor;
import view.LoadCorpusPanel;

import javax.swing.JFrame;
import javax.swing.SwingUtilities;

/**
 * Opens a standalone window for demonstrating Load Corpus.
 */
public class LoadCorpusDemo {
    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {
            int demoMinimumLength = 10;

            InMemoryCorpusStore store = new InMemoryCorpusStore();
            LocalCorpusFileReader reader = new LocalCorpusFileReader();
            LoadCorpusViewModel viewModel = new LoadCorpusViewModel();
            LoadCorpusPresenter presenter = new LoadCorpusPresenter(viewModel);

            LoadCorpusInteractor interactor = new LoadCorpusInteractor(reader, store, presenter, demoMinimumLength);
            LoadCorpusController controller = new LoadCorpusController(interactor);
            LoadCorpusPanel panel = new LoadCorpusPanel(controller, viewModel);

            JFrame frame = new JFrame("Load Corpus");
            frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
            frame.setContentPane(panel);
            frame.setSize(550, 150);
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);

        });
    }
}
