function int_defects_write_inp_cases(casesFile, baseMatFile, abqVer, timeOutTime)
%Write Abaqus input files for every row of cases.csv (from idpy_surrogate.py plan).
%For each case, a PAIR model, a SINGLE (crack A only) model and a
%SINGLE_B (crack B only) model are written to
%abaqus_runs/case_NNNN/{pair,single,single_b}. Crack B alone is modelled as a
%front-surface crack, which is only valid if the loading is the same from both
%surfaces (e.g. uniform crack-face pressure or remote tension). Material, loading, model and output
%settings come from baseMatFile (a paramRangeStruct file for a plate).
%
%Run from the toolbox folder, e.g.
%  int_defects_write_inp_cases('cases.csv', ...
%      'example_A2_paramRangeStruct_elastic_twin.mat', 'abaqus', 600)

if nargin < 4, timeOutTime = 600; end
if nargin < 3, abqVer = 'abaqus'; end

toolDir = fileparts(mfilename('fullpath'));
addpath(toolDir);
cases = readtable(casesFile);
loaded = load(baseMatFile);
base = loaded.paramRangeStruct;
assert(strcmpi(base.geometryParams.geometryType,'plate'), 'Base file must be a plate model.');

if ~strcmpi(base.materialParams.type,'linear elasticity')
    warning(['Plasticity: the load level matters. Check that the load and plate size in ', ...
        '%s suit the thickness b in the cases file.'],baseMatFile);
end

%Use one material and one load for every case
base.materialParams.nu = base.materialParams.nu(1);
if isfield(base.loadingParams,'CFPArray') && iscell(base.loadingParams.CFPArray)
    base.loadingParams.CFPArray = base.loadingParams.CFPArray(1,:);
end
for f = {'loadMagnitude','pressureMagnitude'}
    if isfield(base.loadingParams,f{1})
        base.loadingParams.(f{1}) = base.loadingParams.(f{1})(1,:);
    end
end
base.modelParams.rpA2 = NaN;    %NaN = automatic crack-tip zone size
base.modelParams.rpB2 = NaN;

%Remove the base file's own geometry ranges, so they can't conflict
drop = {'aB1Overb','dOverb','dOveraA1','dOverMax_aA1_2aB1','twoaA2OverdCents', ...
    'overlapRatio','normalisedOffset','sOverb','d2Overa','d2Overb','SOvera', ...
    'SOverb','SOverc','SOverSqrtac','normalisedOffsetY'};
base.geometryParams = rmfield(base.geometryParams, ...
    intersect(drop, fieldnames(base.geometryParams)));

opposite = ismember('s_over_b', cases.Properties.VariableNames);
buried = ismember('d2_over_b', cases.Properties.VariableNames);  %Crack B buried
startDir = pwd;
restore = onCleanup(@() cd(startDir));
kinds = {'pair','single','single_b'};
masters = {'IntCrackJob1_6.0.4_master.py','IntCrackJob1_6.0.4_single_master.py', ...
    'IntCrackJob1_6.0.4_single_master.py'};

for i = 1:height(cases)
    for j = 1:3
        folder = fullfile(startDir,'abaqus_runs',sprintf('case_%04d',cases.case_id(i)),kinds{j});
        if exist(fullfile(folder,'abaqus_param_files','workspace_dump.mat'),'file')
            continue    %Already written
        end
        if ~exist(folder,'dir'), mkdir(folder); end
        paramRangeStruct = base;
        g = paramRangeStruct.geometryParams;
        g.b = cases.b(i);
        g.aA1Overb = cases.aA1_over_b(i);
        g.aA1OveraA2 = cases.aA1_over_aA2(i);
        g.singleCrackFlag = (j > 1);
        if j == 3     %Crack B's size, modelled on its own
            g.aA1Overb = cases.aA1_over_b(i) * cases.aB1_over_aA1(i);
            g.aA1OveraA2 = cases.aB1_over_aB2(i);
        end
        g.subsurfaceAFlag = false;
        g.subsurfaceBFlag = false;
        if buried && j == 3     %Buried crack B on its own, at the same depth
            g.subsurfaceAFlag = true;
            g.d2Overb = cases.d2_over_b(i);
        end
        if j == 1
            g.aB1OveraA1 = cases.aB1_over_aA1(i);
            g.aB1OveraB2 = cases.aB1_over_aB2(i);
            g.oppositeFlag = opposite;
            if buried
                %Give dOverb (found by idpy_surrogate) rather than sOverb, which the
                %toolbox scales by yB, not b, for buried cracks
                g.subsurfaceBFlag = true;
                g.d2Overb = cases.d2_over_b(i);
                g.dOverb = cases.d(i)/cases.b(i);
            elseif opposite
                g.sOverb = cases.s_over_b(i);
            else
                g.dOverb = cases.d_over_b(i);
            end
        end
        paramRangeStruct.geometryParams = g;
        save(fullfile(folder,'params.mat'),'paramRangeStruct');
        copyfile(fullfile(toolDir,masters{j}), folder);
        cd(folder);
        try
            int_defects_write_inp_parametric('params.mat',masters{j},abqVer,timeOutTime);
        catch err
            warning('Case %d (%s) failed: %s',cases.case_id(i),kinds{j},err.message);
        end
        cd(startDir);
    end
end

%Report which models have an .inp file
missing = {};
for i = 1:height(cases)
    for j = 1:3
        name = fullfile('abaqus_runs',sprintf('case_%04d',cases.case_id(i)),kinds{j});
        if isempty(dir(fullfile(name,'abaqus_param_files','000001','*.inp')))
            missing{end+1} = name; %#ok<AGROW>
        end
    end
end
fprintf('%d of %d models have an .inp file.\n', 3*height(cases)-numel(missing), 3*height(cases));
fprintf('  missing: %s\n', missing{:});
end
