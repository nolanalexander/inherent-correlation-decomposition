# Project Guidelines

## Environments

  - ### Package Management
    - Use UV for package management unless otherwise specified. Whenever installing a packages, add them to the pyproject.toml and update reading from pyproject.toml. If using something other than UV like Anaconda, update the appropriate file (e.g. environment.yaml)
    - Name the environment the save name as the project unless otherwise specified. By default, use the first environment named in pyproject.toml (or equivalent file).

## Code writing

- ### Pipeline
  - The general pipeline should be (1) data collection, (2) data preprocessing, (3) running benchmark models, and (4) running the novel model

- ### Script Location
  - Save all python scripts to the folder pysrc. For other languages like c++, create and save code in appropriate folder names like cppsrc for example.

- ### Imports
  - All non-local imports should come first at the top. Then, if there are any local imports, leave a newline between the non-local imports and then list all local imports.
  - Imports should always be at the top of the file, and not appear in the middle of the file unless otherwise specified.

- ### Functions
  - When writing code, try to minimize the amount of repeated code. For generic code like creating directories or logging, create a function in helpers.py and call those functions. For more specific functions used by other scripts, create a script with those functions that other scripts will import.
  - When writing functions, specify what the variable types are, and what the return type is. Always write a docstring detailing what the function does and what the variables and return objects are.

- ### Variable Names
  - Make all variable names of dataframes end with "_df", series end with "_srs", lists end with "_list", arrays end with "_arr". Two dimensional arrays should end with "_mat". Dictionaries should be named with the convention "x_to_y" where x is the name for the keys and y is the name for the values.

- ### Efficiency and loops
  - Write code efficiently while still keeping readability. Remove redundant calculations by passing optional parameters.
  - Use tqdm whenever there is a loop that will likely take more than 30 seconds to finish. If there are nested loops, either use itertools.product to make it a single loop or if that is not possible, only put the tqdm on the outside loop.
  - In general, try to avoid loops and vectorize whenever you can.

- ### Logging
  - When writing code that is not small test code, use logging instead of print, and save the logging results to the log directory. Reset the log files at each run. Add logging statements describing what is being done in the code rather than comments. Also frequently print out the bottom 5 tail of dataframes, series, and arrays when they are being processed. Logging should be saved to the log folder.
  - Do not pass a logger instance around in functions unless specifically asked for, only use the syntax logging.info. For any file that will have logging and is run with main, call hlp.setup_logging once at the top of the file.

- ### Commenting
  - Unless otherwise specified, very rarely include comments to the code other than docstrings at the top of the file and in functions. Details that normally would be put in comments should instead be included in logging. Exceptions where comments can be used are when there are formulas that are being translated into code, references to formulas from a paper in the papers folder, or comments have been manually added. Always include important details like deviations in implementation from papers in comments.

- ### Symbol Usage
  - Do not use symbols like ✓ and ⚠ unless specifically asked for. You can use words like success or warning instead if necessary.

- ### Parameterization
  - Make most exact numbers used in functions parameters to those functions with a default value that is set. The default value should be set after the equal sign in the function definition instead of being set to a variable that defines the default somewhere else in the file.
  - Use a PARAMS.yaml file to store directories, file names, URLs, that are not created with variables. Lists, and dictionaries that are used in multiple scripts and are not created with variables should be saved in PARAMS.yaml. In the code, read from the PARAMS.yaml file to get those directories, file names, etc. using PARAMS = hlp.get_params().

- ### Timing
  - Time all main functions and log at the end when the main function is completed how many long it took to run. If it took less than 1 hour, log how many minutes it took. If it took less than 1 second, log how many seconds it took. Use the function in helpers called print_completed_time to log this.

- ### Random Seed
  - Whenever there is code that uses randomness, use a random seed and set it to 0.

- ### Warnings vs. Exceptions
  - If something would lead to no calculations being done, such as being unable to locate or collect data, or all values being NaN, instead of failing silently by issuing a warning, raise an exception.

- ### Formulas
  - When implementing a mathematical formula as code, add a comment showing the equation in LaTex and the name or description what the formula is. When replicating a paper that has equations, for any parts of the code that replicates an equation, add comments specifying the equation numbers.

- ### Separation of Scripts
  - Try to separate out files so that there is generally no more than 500 lines of code in one file. Do not force a split into multiple files if it does not make sense structurally.
  - Generally to keep all the code for a specific model in one file even if it is over 500 lines of code unless it is over 1000 lines and it makes structural sense structurally to break it into smaller files.

- ### Checkpointing
  - Write code that allows picking up where you left off instead of having to start over completely ever time.
  - Make sure to add a force_rerun parameter that when set to True will force a complete rerun from the beginning

- ### Replication
  - When replicating a paper, follow the paper exactly unless the paper has technical issues where the code must be modified in order for the model to work properly.
  - Do not arbitrarily implement something else from another paper, follow the given paper.

## Data

  - ### Data collection
    - When the data can be collected from online, write a script that can collect this data when run instead of grabbing it once.

  - ### Saving data
    - Save data to the appropriate subfolder. Create nested subsubfolders appropriately so that the data is organized
    - Whenever saving data, save all data where the total number of rows times columns is less than 10 million as csv, otherwise save to parquet unless commands or comments specifically ask to save in another format. For the filenames of the csv, make it similar to the dataframe variable name being saved off, but replace "_df" with "_data".
    - When working with dataframe that have multiple indentifier columns, make those columns a multi-index, and save those off with the index.
    - Save off intermediate data that is not too large so that we can see intermediate results and not have to restart completely every time
    - Save raw data including any downloaded from online in the data/raw folder. Save preprocessed data that includes all preprocessing needed to be input to a model in the data/preprocessed. Save all final results after a model is run in data/processed.

  - ### Plotting
    - Always include proper titles and labels in plots
    - Save all plots to the plot folder

## Testing and Debugging

  - ### Testing
    - When writing or updating code, always run the code to make sure it works properly. Check the output to make sure it seems to do what was originally asked. Always run the entire scripts you have written after writing them, unless the prompt specifies that the code will take a long time to run. In that case, just run a smaller test of the code.
    - Store all test code in pysrc/test/

  - ### Unit Testing
    - Write unit tests when you can, and try to cover edge cases. Ensure that the unit tests do not take up too much computation time.
    - Use pytest for unit testing unless otherwise specified
    - Store all unit_test code in pysrc/unit_test/
    
  - ### Debugging
    - Do not change to use a different method without asking just because it seems to take a long time if that method was specifically asked for.
    - When there is an issue, figure out the root cause of the issue. Do not use an arbitrary workaround to try to make it pass checks. Below are examples:
      - Do not arbitrarily increase tolerance to get results to pass
      - Do not modify non-default parameters that are arbitrary and do not get to the root cause of the issue just to try to get the results to pass
      - Do not modify required parameters to reduce complexity like data size
    - When fixing an issue, make sure that fix does not break anything else and does not cause any cascading issues.
    - When attempting to fix a model, make sure not to fundamentally change the model including creating approximations or reducing the search/sample space, unless the user asks for that.

  - ### Validation
    - Write validation code to ensure that a model is working appropriately including passing all checks.
    - Store all validation code in pysrc/valdiation/

## Code Changes

  - ### Refactoring
    - When making refactoring code changes, make sure the changes do not cause breaking issues and that the code still works exactly like it did before just better organized and/or faster.

  - ### Suggestions
    - When offering suggestions for code changes including for attempting to solve issues, always explain the pros and cons of each alternative. Generally try to have many different alternatives so the user can compare between them.

## Directories

  - ### Default Directories
    - IMPORTANT: At the start of any conversation, immediately check if the default folder structure and files exist. If any folders or files are missing, create them before doing any other work.
    - By default, a project should always have these folders and files:
      - data
        - preprocessed
        - processed
        - raw
      - plots
      - documentation
      - log
      - old
      - papers
      - pysrc
        - test
        - validation
      - pyproject.toml (if using UV) (or equivalent like environment.yml if using Anaconda)
      - PARAMS.yaml

  - ### Directory paths
    - When reading or saving paths, use the os package os.path.join so that the code will work on Windows or Mac. When creating directories, import the class helpers as hlp, and call hlp.mkdir to make the filepath. Do not use relative directories based on where the file is being called from like os.path.dirname(__file__).

    - In PARAMS.yaml, store directories and filenames hierarchically to avoid repetition:
      - Use a hierarchical structure where directories don't repeat parent paths
      - Example: Instead of `data_preprocessed_datasets_dir: data/preprocessed/datasets`, use:
        - `data_dir: data`
        - `data_preprocessed_dir: preprocessed`
        - `datasets_subdir: datasets`
      - Filenames should be stored as just the filename without any directory path (e.g., dataset_id_file: dataset_id.csv)
      - In code, use os.path.join to combine directory components and filenames:
        - Example: `os.path.join(PARAMS['base_dir'], PARAMS['data_dir'], PARAMS['data_preprocessed_dir'], PARAMS['datasets_subdir'])`
        - Example: `os.path.join(PARAMS['base_dir'], PARAMS['data_dir'], PARAMS['data_raw_dir'], PARAMS['dataset_id_file'])`
      - This hierarchical approach avoids repetition, allows for flexible path construction, and easier maintenance
      - Always include the base_dir, which is often set to "." as the first directory in the os.path.join

  - ### old Folder
    - Do not read or modify any code in the "old" folder unless specifically asked for. When prompted to edit all code in the project, this should be interpreted as all code except any code in folders called "old" or "Old".

- ### Documentation

  - ### Project Documentation
    - Write and update documentation whenever you write code, and keep the documentation well organized. Write all documentation in the documentation folder. When writing documentation, only write in markdown format. This includes all _readme files except the main "README.md" file. When writing documentation, have all filenames all be lowercase.

  - ### Work log
    - Write all work logs in the work_log folder. Every time you write code, log what you did in a work log md file for that day. Have the filename be in the format work_log_yyyymmdd.md.