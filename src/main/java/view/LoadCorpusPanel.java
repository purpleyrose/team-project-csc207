package view;

import interface_adapter.load_corpus.LoadCorpusController;
import interface_adapter.load_corpus.LoadCorpusViewModel;

import javax.swing.JButton;
import javax.swing.JFileChooser;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.filechooser.FileNameExtensionFilter;
import java.io.File;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Lets users select local text files and see the load result.
 */
public class LoadCorpusPanel extends JPanel{

    public LoadCorpusPanel(LoadCorpusController controller, LoadCorpusViewModel viewModel){
        JButton loadButton = new JButton("Load Text");
        JLabel messageLable = new JLabel("Select one or more text files.");

        JFileChooser fileChooser = new JFileChooser();
        fileChooser.setMultiSelectionEnabled(true);
        fileChooser.setFileFilter(new FileNameExtensionFilter("Text files", "txt"));
        fileChooser.setAcceptAllFileFilterUsed(false);

        loadButton.addActionListener(event -> {
            int choice = fileChooser.showOpenDialog(this);

            if(choice == JFileChooser.APPROVE_OPTION){
                List<Path> paths = new ArrayList<>();

                for(File file : fileChooser.getSelectedFiles()){
                    paths.add(file.toPath());
                }

                controller.execute(paths);
                messageLable.setText(viewModel.getMessage());
            }
        });
        add(loadButton);
        add(messageLable);
    }
}
