function int_defects_run_cases(abqVer, timeOutTime, noCPUs)
%Run all models written by int_defects_write_inp_cases, one at a time.
%Output files are kept. Models that already have a .dat file are skipped.
if nargin < 3, noCPUs = 4; end
if nargin < 2, timeOutTime = 44000; end
if nargin < 1, abqVer = 'abaqus'; end

addpath(fileparts(mfilename('fullpath')));
startDir = pwd;
restore = onCleanup(@() cd(startDir));
dumps = dir(fullfile('abaqus_runs','case_*','*','abaqus_param_files','workspace_dump.mat'));
for i = 1:numel(dumps)
    paramDir = dumps(i).folder;
    S = load(fullfile(paramDir,dumps(i).name),'paramLogStruct','filenamesStruct');
    cd(fileparts(paramDir));
    try
        int_defects_run_parametric_parallel(S.paramLogStruct,S.filenamesStruct, ...
            abqVer,timeOutTime,1,noCPUs,false,true);
    catch err
        warning('%s failed: %s',paramDir,err.message);
    end
    cd(startDir);
end
end
