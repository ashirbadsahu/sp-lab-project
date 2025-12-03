%% SP Project Part 2: Beat Finding (cleaned comments)
clc; clear; close all;

files = {'File1.wav', 'File2.wav', 'File3.wav', 'File4.wav'};

for f_idx = 1:length(files)
    fname = files{f_idx};
    if ~isfile(fname), continue; end

    fprintf('\nProcessing: %s\n', fname);

    %% Load and envelope
    [x, Fs] = audioread(fname);
    if size(x, 2) > 1, x = mean(x, 2); end
    x = x / max(abs(x));

    window_size = round(0.02 * Fs);
    b = ones(1, window_size) / window_size;
    energy_env = sqrt(conv(x.^2, b, 'same'));

    %% Peak finding
    min_dist_time = 0.1;
    min_dist = round(min_dist_time * Fs);
    threshold = 0.1;

    [pks, locs] = findpeaks_custom(energy_env, threshold, min_dist);
    num_hits = length(locs);
    fprintf('-> Detected %d hits.\n', num_hits);
    if num_hits == 0, continue; end

    %% Features and durations
    features = zeros(num_hits, 2);
    durations = zeros(num_hits, 1);

    for k = 1:num_hits
        idx = locs(k);

        % Find start
        start_idx = idx;
        while start_idx > 1 && energy_env(start_idx) > 0.1 * pks(k)
            start_idx = start_idx - 1;
        end

        % Determine search limit (next beat or 1s)
        if k < num_hits, next_beat_loc = locs(k+1); else next_beat_loc = length(x); end
        search_limit = min([length(x), next_beat_loc - 1, idx + Fs]);

        end_idx = idx;
        while end_idx < search_limit && energy_env(end_idx) > 0.1 * pks(k)
            end_idx = end_idx + 1;
        end

        durations(k) = (end_idx - start_idx) / Fs;

        % Extract features from segment
        segment = x(start_idx:end_idx);
        if isempty(segment), continue; end
        features(k,1) = mean(abs(diff(sign(segment)))) / 2; % ZCR

        Lseg = length(segment);
        if Lseg > 0
            Y = abs(fft(segment));
            Y = Y(1:floor(Lseg/2)+1);
            f = (0:floor(Lseg/2))' * (Fs/Lseg);
            if sum(Y) > 0, features(k,2) = sum(f .* Y) / sum(Y); end
        end
    end

    %% Clustering (simple k-means)
    if std(features) > 0
        feat_norm = (features - mean(features)) ./ std(features);
    else
        feat_norm = features;
    end

    if num_hits > 3
        [idx_cluster, C] = simple_kmeans(feat_norm, 3);
        counts = histcounts(idx_cluster, 1:4);
        if any(counts < 0.05 * num_hits)
            [idx_cluster, C] = simple_kmeans(feat_norm, 2);
            optimal_k = 2;
        else
            optimal_k = 3;
        end
    else
        idx_cluster = ones(num_hits, 1);
        optimal_k = 1;
    end

    fprintf('-> Clustered into %d groups.\n', optimal_k);

    %% Print results
    fprintf('\n Hit # | Time (s) | Duration (s) | Group\n');
    fprintf('----------------------------------------\n');
    for k = 1:num_hits
        fprintf(' %02d    | %6.3f   | %6.3f       | %d\n', k, locs(k)/Fs, durations(k), idx_cluster(k));
    end

    %% Plotting
    time = (0:length(x)-1)/Fs;
    figure('Name', ['Results: ' fname]);
    subplot(2,1,1);
    plot(time, x, 'Color', [0.8 0.8 0.8]); hold on;
    plot(time, energy_env, 'k');

    colors = lines(3);
    for k=1:num_hits
        scatter(locs(k)/Fs, pks(k), 50, colors(idx_cluster(k),:), 'filled');
    end
    title(['Detected Hits (' fname ')']);

    subplot(2,1,2);
    gscatter_custom(features(:,1), features(:,2), idx_cluster, colors);
    title('Instrument Groups (Features)');
    xlabel('ZCR'); ylabel('Spectral Centroid');
end

%% Helper functions
function [idx, C] = simple_kmeans(X, k)
    n = size(X, 1);
    rng(42);
    perm = randperm(n);
    C = X(perm(1:k), :);
    idx = zeros(n, 1);
    old_idx = ones(n, 1);
    for iter = 1:50
        for i = 1:n
            dists = sum((X(i,:) - C).^2, 2);
            [~, min_i] = min(dists);
            idx(i) = min_i;
        end
        if isequal(idx, old_idx), break; end
        old_idx = idx;
        for j = 1:k
            if sum(idx==j) > 0, C(j,:) = mean(X(idx==j, :), 1); end
        end
    end
end

function [pks, locs] = findpeaks_custom(sig, min_h, min_d)
    pks = []; locs = [];
    for i = 2:length(sig)-1
        if sig(i) > sig(i-1) && sig(i) > sig(i+1) && sig(i) > min_h
            if isempty(locs) || (i - locs(end) > min_d)
                locs = [locs; i];
                pks = [pks; sig(i)];
            elseif sig(i) > pks(end)
                pks(end) = sig(i);
                locs(end) = i;
            end
        end
    end
end

function gscatter_custom(x, y, group, clrs)
    hold on;
    ug = unique(group);
    for i = 1:length(ug)
        g = ug(i);
        scatter(x(group==g), y(group==g), 50, clrs(g,:), 'filled');
    end
    grid on;
end