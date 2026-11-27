function run_opengrf(cfg_json)
% Run OpenGRF (run_OpenGRF_from_config) from the JSON config written by rgb2biomech.grf and save the result paths.
%   matlab -batch "addpath('<package>/matlab'); run_opengrf('<out>/opengrf_cfg.json')"
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'signal_shims'));   % butter / filtfilt without the Signal Processing Toolbox
c = jsondecode(fileread(cfg_json));
addpath(c.OpenGRFDir);
cfg = struct();
f = {'ModelPath','IKPath','ExternalForceSetupPath','TimeStart','TimeEnd','PenetrationMM', ...
     'Ground_R_Foot_T_A','Ground_R_Foot_T_B','Ground_L_Foot_T_A','Ground_L_Foot_T_B', ...
     'Ground_R_Hand_T','Ground_L_Hand_T','x_angle','z_angle','AutoFreq','Freq'};
for i = 1:numel(f)
    cfg.(f{i}) = c.(f{i});
end
cfg.ContactBodies = c.ContactBodies;
t0 = tic;
out = run_OpenGRF_from_config(cfg);
wall = toc(t0);
res = struct('PredictedGRFFile', char(out.PredictedGRFFile), 'ElapsedTimeSeconds', out.ElapsedTimeSeconds, ...
             'WallSeconds', wall, 'ModelProcessedPath', char(out.ModelProcessedPath));
fid = fopen(fullfile(fileparts(cfg_json), 'opengrf_result.json'), 'w');
fprintf(fid, '%s', jsonencode(res));
fclose(fid);
fprintf('OpenGRF done in %.1f s\n', wall);
end
