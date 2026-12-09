package app;

import data_access.ActiveModelStore;
import data_access.InMemoryCorpusStore;
import data_access.InMemoryGutenbergDataAccessObject;
import data_access.LocalCorpusFileReader;
import data_access.LocalGeneratedTextWriter;
import data_access.PlaceholderCorpusDataAccessObject;
import data_access.TgswModelWeightsDataAccessObject;
import entities.Corpus;
import entities.DefaultTokenizerFactory;
import interface_adapter.corpus_overview.CorpusOverviewPresenter;
import interface_adapter.corpus_overview.CorpusOverviewViewModel;
import interface_adapter.export_text.ExportTextController;
import interface_adapter.export_text.ExportTextPresenter;
import interface_adapter.generate_text.GenerateTextController;
import interface_adapter.generate_text.GenerateTextPresenter;
import interface_adapter.generate_text.GenerateTextViewModel;
import interface_adapter.load_corpus.LoadCorpusController;
import interface_adapter.load_corpus.LoadCorpusPresenter;
import interface_adapter.load_corpus.LoadCorpusViewModel;
import interface_adapter.save_load_model.LoadModelPresenter;
import interface_adapter.save_load_model.SaveLoadModelController;
import interface_adapter.save_load_model.SaveLoadModelViewModel;
import interface_adapter.save_load_model.SaveModelPresenter;
import interface_adapter.train_model.TrainModelController;
import interface_adapter.train_model.TrainModelPresenter;
import interface_adapter.train_model.TrainingViewModel;
import java.awt.BorderLayout;
import java.awt.CardLayout;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.util.List;
import javax.swing.BorderFactory;
import javax.swing.JFrame;
import javax.swing.JPanel;
import javax.swing.JToggleButton;
import model.DefaultModelFactory;
import torch.FastTensorFactory;
import trainer.LanguageModelTrainer;
import use_case.export_text.ExportTextInteractor;
import use_case.generate_text.GenerateTextDataAccessInterface;
import use_case.generate_text.GenerateTextInteractor;
import use_case.generate_text.GenerateTextOutputBoundary;
import use_case.generate_text.TemperatureTokenSampler;
import use_case.gutenberg_import.DownloadDataAccessInterface;
import use_case.gutenberg_search.SearchDataAccessInterface;
import use_case.load_corpus.LoadCorpusInteractor;
import use_case.save_load_model.LoadModelInteractor;
import use_case.save_load_model.ModelWeightsDataAccessInterface;
import use_case.save_load_model.SaveModelInteractor;
import use_case.train_model.ModelTrainer;
import use_case.train_model.TrainModelDataAccessInterface;
import use_case.train_model.TrainModelInteractor;
import use_case.train_model.TrainModelOutputBoundary;
import view.GenerateTextView;
import view.LoadCorpusPanel;
import view.ModelFilePanel;
import view.SegmentedControl;
import view.Theme;
import view.TrainingView;

/**
 * Builds the application one view and one use case at a time. Each use case
 * owner adds an {@code addXView()} and {@code addXUseCase()} pair here, and
 * {@link Main} chains the calls.
 *
 * <p>Add a view before its use case: the use case connects its controller to
 * the view.</p>
 */
public class AppBuilder {

    /** Holds every view; one is shown at a time. */
    private final CardLayout cardLayout = new CardLayout();
    /** The panel that the views are added to. */
    private final JPanel cardPanel = new JPanel(cardLayout);

    /** Where Train Model reads the corpus from. */
    private final TrainModelDataAccessInterface corpusDataAccess =
            new PlaceholderCorpusDataAccessObject();
    /** The model the app is using: the last one trained. Generate Text reads it from here. */
    private final ActiveModelStore activeModelStore = new ActiveModelStore();
    private final InMemoryCorpusStore corpusStore = new InMemoryCorpusStore();
    /** The trainer Train Model uses. Swap in the real trainer here. */
    private final ModelTrainer modelTrainer = new LanguageModelTrainer(
            new DefaultModelFactory(), LanguageModelTrainer.TRANSFORMER,
            activeModelStore::setActiveModel);

    /** The training view model, created by {@link #addTrainingView()}. */
    private TrainingViewModel trainingViewModel;
    /** The training view, created by {@link #addTrainingView()}. */
    private TrainingView trainingView;

    /** The Generate Text view model, created by {@link #addGenerateTextView()}. */
    private GenerateTextViewModel generateTextViewModel;
    /** The Generate Text view, created by {@link #addGenerateTextView()}. */
    private GenerateTextView generateTextView;
    /** The Load Corpus Panel, created by{@link #addLoadCorpus()}. */
    private LoadCorpusPanel loadCorpusPanel;
    /** The Save Model and Load Model buttons, created by {@link #addSaveLoadModelUseCase()}. */
    private ModelFilePanel modelFilePanel;
    private CorpusOverviewViewModel corpusOverviewViewModel;
    private CorpusOverviewPresenter corpusOverviewPresenter;

    /** Creates an empty builder. */
    public AppBuilder() {
        cardPanel.setBackground(Theme.BACKGROUND);
        corpusStore.setActiveCorpus(new Corpus(List.of(), 10));
    }

    /**
     * Adds the Train Model screen.
     *
     * @return this builder
     */
    public AppBuilder addTrainingView() {
        trainingViewModel = new TrainingViewModel();
        trainingView = new TrainingView(trainingViewModel);
        cardPanel.add(trainingView, trainingView.getViewName());
        return this;
    }

    /**
     * Adds the Generate Text screen.
     *
     * @return this builder
     */
    public AppBuilder addGenerateTextView() {
        generateTextViewModel = new GenerateTextViewModel();
        generateTextView = new GenerateTextView(generateTextViewModel);
        cardPanel.add(generateTextView, generateTextView.getViewName());
        return this;
    }

    /**
     * Adds the Train Model use case and connects it to the training view.
     *
     * @return this builder
     * @throws IllegalStateException if {@link #addTrainingView()} has not been called
     */
    public AppBuilder addTrainModelUseCase() {
        return addTrainModelUseCase(corpusStore);
    }

    /**
     * Adds the Train Model use case, training on the corpus from the given source.
     *
     * @param corpusSource where Train Model reads the corpus from
     * @return this builder
     * @throws IllegalStateException if {@link #addTrainingView()} has not been called
     */
    public AppBuilder addTrainModelUseCase(TrainModelDataAccessInterface corpusSource) {
        if (trainingView == null) {
            throw new IllegalStateException("Call addTrainingView() before addTrainModelUseCase()");
        }
        TrainModelOutputBoundary presenter = new TrainModelPresenter(trainingViewModel);
        TrainModelInteractor interactor =
                new TrainModelInteractor(corpusSource, presenter, modelTrainer);
        trainingView.setTrainModelController(new TrainModelController(interactor));
        return this;
    }

    /** Builds a fully usable offline Gutenberg tab, without depending on the unmerged real DAO. */
    public AppBuilder addGutenbergImport() {
        InMemoryGutenbergDataAccessObject offlineDao = new InMemoryGutenbergDataAccessObject();
        return addGutenbergImport(offlineDao, offlineDao);
    }

    /** Select real DAOs on an integration branch, or the fake pair for offline development. */
    public AppBuilder addGutenbergImport(SearchDataAccessInterface searchDao,
                                         DownloadDataAccessInterface downloadDao) {
        if (loadCorpusPanel == null || corpusOverviewPresenter == null) {
            throw new IllegalStateException("Call addLoadCorpus() before addGutenbergImport()");
        }
        GutenbergPanelFactory.Components components = GutenbergPanelFactory.create(
                searchDao, downloadDao, corpusStore);
        loadCorpusPanel.setGutenbergImportPanel(components.panel());
        components.importViewModel().addPropertyChangeListener(event -> {
            if ("state".equals(event.getPropertyName())
                    && components.importViewModel().getState().successful()) {
                corpusOverviewPresenter.present(corpusStore.getCorpus());
            }
        });
        corpusOverviewPresenter.present(corpusStore.getCorpus());
        return this;
    }

    /**
     * Adds the Generate Text use case, generating with the model Train Model last trained.
     *
     * @return this builder
     * @throws IllegalStateException if {@link #addGenerateTextView()} has not been called
     */
    public AppBuilder addGenerateTextUseCase() {
        return addGenerateTextUseCase(activeModelStore);
    }

    /**
     * Adds the Generate Text use case and connects it to the Generate Text view.
     *
     * @param modelSource looks up the active model for each request and returns an empty
     *                    optional when no model is available
     * @return this builder
     * @throws IllegalStateException if {@link #addGenerateTextView()} has not been called
     */
    public AppBuilder addGenerateTextUseCase(GenerateTextDataAccessInterface modelSource) {
        if (generateTextView == null) {
            throw new IllegalStateException(
                    "Call addGenerateTextView() before addGenerateTextUseCase()");
        }
        GenerateTextOutputBoundary presenter = new GenerateTextPresenter(generateTextViewModel);
        GenerateTextInteractor interactor = new GenerateTextInteractor(
                modelSource, presenter, new TemperatureTokenSampler());
        generateTextView.setGenerateTextController(new GenerateTextController(interactor));
        return this;
    }

    /**
     * Adds the Load Corpus screen and connects it to the shared corpus store.
     *
     * @return this builder
     */
    public AppBuilder addLoadCorpus() {
        LoadCorpusViewModel viewModel = new LoadCorpusViewModel();
        LoadCorpusPresenter presenter = new LoadCorpusPresenter(viewModel);
        LoadCorpusInteractor interactor = new LoadCorpusInteractor(
                new LocalCorpusFileReader(), corpusStore, presenter, 10);
        LoadCorpusController controller = new LoadCorpusController(interactor);

        loadCorpusPanel = new LoadCorpusPanel(controller, viewModel);
        cardPanel.add(loadCorpusPanel, "loadCorpus");
        corpusOverviewViewModel = new CorpusOverviewViewModel();
        corpusOverviewPresenter = new CorpusOverviewPresenter(corpusOverviewViewModel);
        loadCorpusPanel.bindCorpusOverview(corpusOverviewViewModel);
        viewModel.addPropertyChangeListener(event -> {
            if ("corpus".equals(event.getPropertyName())) {
                corpusOverviewPresenter.present(corpusStore.getCorpus());
            }
        });
        corpusOverviewPresenter.present(corpusStore.getCorpus());
        return this;
    }

    /**
     * Connects Save Output on the Generate tab to the local UTF-8 file writer.
     *
     * @return this builder
     * @throws IllegalStateException if {@link #addGenerateTextView()} has not been called
     */
    public AppBuilder addExportTextUseCase() {
        if (generateTextView == null) {
            throw new IllegalStateException(
                    "Call addGenerateTextView() before addExportTextUseCase()");
        }
        ExportTextPresenter presenter = new ExportTextPresenter(generateTextViewModel);
        ExportTextInteractor interactor =
                new ExportTextInteractor(new LocalGeneratedTextWriter(), presenter);
        generateTextView.setExportTextController(new ExportTextController(interactor));
        return this;
    }

    /**
     * Adds the Save Model and Load Model buttons to the top bar and connects them to the
     * model store that Train Model and Generate Text share. A loaded model replaces the
     * trained one, so Generate Text uses it next.
     *
     * @return this builder
     */
    public AppBuilder addSaveLoadModelUseCase() {
        SaveLoadModelViewModel viewModel = new SaveLoadModelViewModel();
        ModelWeightsDataAccessInterface weights = new TgswModelWeightsDataAccessObject(
                new DefaultModelFactory(), new DefaultTokenizerFactory(), new FastTensorFactory());
        SaveModelInteractor save = new SaveModelInteractor(
                activeModelStore, weights, new SaveModelPresenter(viewModel));
        LoadModelInteractor load = new LoadModelInteractor(
                weights, activeModelStore, new LoadModelPresenter(viewModel));
        modelFilePanel = new ModelFilePanel(viewModel);
        modelFilePanel.setController(new SaveLoadModelController(save, load));
        return this;
    }

    /**
     * Creates the switch between the training and Generate Text views.
     *
     * @return the navigation panel
     */
    private JPanel buildNavigation() {
        SegmentedControl tabs = new SegmentedControl(Theme.BORDER);
        if (loadCorpusPanel != null) {
            tabs.addOption("Corpus", () -> cardLayout.show(cardPanel, "loadCorpus"));
        }
        JToggleButton train = tabs.addOption("Train",
                () -> cardLayout.show(cardPanel, trainingView.getViewName()));
        tabs.addOption("Generate",
                () -> cardLayout.show(cardPanel, generateTextView.getViewName()));
        // The training screen is the one shown first, so its tab starts selected.
        train.setSelected(true);

        JPanel navigation = new JPanel(new FlowLayout(FlowLayout.LEADING, 0, 0));
        navigation.setBackground(Theme.BACKGROUND);
        navigation.setBorder(BorderFactory.createEmptyBorder(12, 24, 4, 0));
        navigation.add(tabs);
        return navigation;
    }

    /**
     * Creates the window, showing the training view first when present. If the Generate
     * tab is present, it handles close requests while an export is in progress.
     *
     * @return the window, not yet visible
     */
    public JFrame build() {
        JFrame frame = new JFrame("Text Generation Studio");
        if (generateTextView == null) {
            frame.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
        } else {
            generateTextView.configureWindowClose(frame);
        }
        JPanel topBar = new JPanel(new BorderLayout());
        topBar.setBackground(Theme.BACKGROUND);
        // Keeps the Save Model and Load Model buttons off the window's right edge.
        topBar.setBorder(BorderFactory.createEmptyBorder(0, 0, 0, 24));
        if (trainingView != null && generateTextView != null) {
            topBar.add(buildNavigation(), BorderLayout.WEST);
        }
        if (modelFilePanel != null) {
            topBar.add(modelFilePanel, BorderLayout.EAST);
        }
        JPanel root = new JPanel(new BorderLayout());
        if (topBar.getComponentCount() > 0) {
            root.add(topBar, BorderLayout.NORTH);
        }
        root.add(cardPanel, BorderLayout.CENTER);
        frame.setContentPane(root);
        frame.setMinimumSize(new Dimension(1000, 680));
        if (trainingView != null) {
            cardLayout.show(cardPanel, trainingView.getViewName());
        }
        frame.pack();
        frame.setLocationRelativeTo(null);
        return frame;
    }
}
