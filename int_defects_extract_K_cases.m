function int_defects_extract_K_cases(outFile, quantity)
%Write results.csv (case_id,position,K_single,K_pair,crack) for both cracks from the
%.dat files made by int_defects_run_cases. Run from the toolbox folder.
%position = normalised arc length along the crack front (0 to 1).
%K_I is the mean of all contours except the first. Expects one step with one
%increment (linear elastic). Cases that can't be read are listed and left out.

%quantity = 'k' (default, linear elastic) or 'j' (J-integral, e.g. with plasticity).
%For 'j' the K_single and K_pair columns hold sqrt(J) at the LAST increment, so
%the factor is sqrt(J_pair/J_single) at the load level in the base .mat file.

if nargin < 2, quantity = 'k'; end
assert(any(strcmpi(quantity,{'k','j'})),'quantity must be ''k'' or ''j''.');
if nargin < 1, outFile = 'results.csv'; end
addpath(fileparts(mfilename('fullpath')));
folders = dir(fullfile('abaqus_runs','case_*'));
rows = zeros(0,5);
for i = 1:numel(folders)
    name = folders(i).name;
    cid = sscanf(name,'case_%d');
    cracks = 'AB';
    singles = {'single','single_b'};
    for c = 1:2
        try
            [sPair, kPair, vPair] = readK(name,'pair',2,c,quantity);
            [sSingle, kSingle, vSingle] = readK(name,singles{c},1,1,quantity);
            if c == 2
                kPair = fliplr(kPair);  %Crack B nodes run the other way (see plot_KI_over_crack)
            end
            %The meshes may have different numbers of points along the front
            kSingle = interp1(sSingle,kSingle,sPair,'linear');
            assert(all(kSingle > 0),'K_single is not positive everywhere.');
            n = numel(sPair);
            rows = [rows; repmat(cid,n,1), sPair(:), kSingle(:), kPair(:), repmat(c,n,1)]; %#ok<AGROW>
            if max(vPair,vSingle) > 0.05
                warning('%s crack %s: result differs by %.1f%% between contours.', ...
                    name,cracks(c),100*max(vPair,vSingle));
            end
        catch err
            warning('%s crack %s left out: %s',name,cracks(c),err.message);
        end
    end
end
fid = fopen(outFile,'w');
fprintf(fid,'case_id,position,K_single,K_pair,crack\n');
for r = 1:size(rows,1)
    fprintf(fid,'%d,%.6f,%.8g,%.8g,%c\n',rows(r,1:4),'A'+rows(r,5)-1);
end
fclose(fid);
fprintf('%d of %d cases written to %s\n',numel(unique(rows(:,1))),numel(folders),outFile);
end

function [s, k, variation] = readK(caseName, kind, nCracks, crackNo, quantity)
file = fullfile('abaqus_runs',caseName,kind,'abaqus_param_files','000001','IntCrackJob1.dat');
assert(exist(file,'file') == 2,'No %s .dat file.',kind);
assert(~isempty(strfind(fileread(file),'THE ANALYSIS HAS BEEN COMPLETED')), ...
    'The %s analysis did not complete.',kind);
out = read_dat_contour_integral(file,lower(quantity),1);
nTables = size(out,2);
if strcmpi(quantity,'k')
    assert(nTables == nCracks,'Expected %d K tables in the %s model, found %d.', ...
        nCracks,kind,nTables);
    col = crackNo;
else
    %One table per crack per increment: take the last increment
    assert(nTables >= nCracks && mod(nTables,nCracks) == 0, ...
        'Unexpected number of J tables (%d) in the %s model.',nTables,kind);
    col = nTables - nCracks + crackNo;
end
k1 = out{2,col};        %Rows = contours, columns = points.
assert(size(k1,1) >= 3,'Need at least 3 contours.');
used = k1(2:end,:);
if strcmpi(quantity,'j')
    assert(all(used(:) > 0),'J is not positive everywhere.');
    used = sqrt(used);
end
k = mean(used,1);
variation = max((max(used,[],1) - min(used,[],1)) ./ abs(k));
s = linspace(0,1,numel(k));
end
