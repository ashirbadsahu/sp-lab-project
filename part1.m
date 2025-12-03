%% SP Project Part 1: Non-ideal Sampling
clc; clear; close all;

%% Signal Definition
Fs = 1000;              % Sampling Frequency (Hz)
Ts = 1/Fs;              % Sampling Interval 
T_end = 1;              % Duration (seconds)
t_ideal = 0:Ts:T_end;   % Ideal sampling instants nTs
L = length(t_ideal);

% Define 3 Distinct Band-limited Signals
% Signal 1: Low frequency sinusoid
sig1 = @(t) sin(2*pi*10*t); 
% Signal 2: Sum of sinusoids (Beating effect)
sig2 = @(t) 0.5*cos(2*pi*15*t) + 0.3*sin(2*pi*40*t);
% Signal 3: Sinc pulse (Strictly band-limited)
sig3 = @(t) sinc(10*(t - 0.5)); % Centered at 0.5s

% Store in a cell array for looping
signals = {sig1, sig2, sig3};
sig_names = {'10Hz Sine', 'Multi-tone', 'Sinc Pulse'};

%% 2. Scenario (a): Jittered Sampling
% Problem: Sampling occurs at t = nTs + kn*Delta
% Method: Non-uniform interpolation (Spline) to recover values at nTs

fprintf('--- Running Scenario A: Jittered Sampling ---\n');
Delta = Ts/10;          % As specified [cite: 7]
K_values = 1:4;         % Range of K [cite: 9]
MSE_results_A = zeros(length(K_values), 3); % Store errors for 3 signals

figure('Name', 'Scenario A: Reconstruction Examples');

for s_idx = 1:3
    current_sig = signals{s_idx};
    x_ideal = current_sig(t_ideal);
    
    subplot(3, 1, s_idx);
    plot(t_ideal, x_ideal, 'k', 'LineWidth', 1.5); hold on;
    title(['Original Signal: ' sig_names{s_idx}]);
    xlabel('Time (s)'); ylabel('Amplitude');
    
    % Loop through K values for performance quantification
    for k_idx = 1:length(K_values)
        K = K_values(k_idx);
        
        % Generate random integer deviations kn in [-K, K]
        kn = randi([-K, K], 1, L);
        
        % Calculate actual jittered time instants
        t_jitter = t_ideal + (kn * Delta);
        
        % Get samples at these jittered times
        x_hat = current_sig(t_jitter);
        
        % RECONSTRUCTION METHOD: Cubic Spline Interpolation
        % We know the jittered times (t_jitter) and values (x_hat).
        % We want to estimate values at ideal times (t_ideal).
        x_rec = interp1(t_jitter, x_hat, t_ideal, 'spline');
        
        % Calculate Mean Squared Error (MSE)
        err = x_ideal - x_rec;
        MSE_results_A(k_idx, s_idx) = mean(err.^2);
        
        % Plot only the worst case (K=4) for visual demonstration
        if K == 4
            scatter(t_jitter(1:10:end), x_hat(1:10:end), 20, 'r', 'filled'); % Plot subset for visibility
            plot(t_ideal, x_rec, 'g--', 'LineWidth', 1);
        end
    end
    legend('Ideal', 'Jittered Samples (K=4)', 'Reconstructed (K=4)');
end

% Plot Performance vs K [cite: 14]
figure('Name', 'Scenario A Performance');
plot(K_values, MSE_results_A, '-o', 'LineWidth', 2);
grid on;
title('Reconstruction Error vs Jitter Magnitude (K)');
xlabel('K (Max Deviation Integer)'); ylabel('Mean Squared Error (MSE)');
legend(sig_names);


%% 3. Scenario (b): Missing Samples
% Problem: Samples missing with probability p
% Method: Interpolation over missing indices

fprintf('\n--- Running Scenario B: Missing Samples ---\n');
p_range = 0.01:0.01:0.1; % Range 0.01 to 0.1
MSE_results_B = zeros(length(p_range), 3);

figure('Name', 'Scenario B: Reconstruction Examples');

for s_idx = 1:3
    current_sig = signals{s_idx};
    x_ideal = current_sig(t_ideal);
    
    subplot(3, 1, s_idx);
    plot(t_ideal, x_ideal, 'k', 'LineWidth', 1.5); hold on;
    title(['Original Signal: ' sig_names{s_idx}]);
    
    % Monte Carlo simulation for smooth error curves (optional but recommended)
    num_trials = 50; 
    
    for p_idx = 1:length(p_range)
        p = p_range(p_idx);
        trial_errors = zeros(1, num_trials);
        
        for t = 1:num_trials
            % Generate mask: 1 = keep, 0 = drop (prob p)
            mask = rand(1, L) > p; 
            
            % Ensure at least two points exist for interpolation
            if sum(mask) < 2
                mask(1) = 1; mask(end) = 1; 
            end
            
            t_avail = t_ideal(mask);
            x_tilde = x_ideal(mask); % Available samples
            
            % RECONSTRUCTION METHOD: Cubic Spline Interpolation
            % Fill in the gaps between available samples
            x_rec = interp1(t_avail, x_tilde, t_ideal, 'spline');
            
            % Calc Error
            err = x_ideal - x_rec;
            trial_errors(t) = mean(err.^2);
            
            % Visualization for p = 0.1 (last iteration of loop)
            if p_idx == length(p_range) && t == 1
                scatter(t_avail(1:10:end), x_tilde(1:10:end), 10, 'b', 'filled');
                plot(t_ideal, x_rec, 'm--', 'LineWidth', 1);
            end
        end
        MSE_results_B(p_idx, s_idx) = mean(trial_errors);
    end
    legend('Ideal', 'Available Samples (p=0.1)', 'Reconstructed');
end

% Plot Performance vs p
figure('Name', 'Scenario B Performance');
plot(p_range, MSE_results_B, '-o', 'LineWidth', 2);
grid on;
title('Reconstruction Error vs Drop Probability (p)');
xlabel('Probability of Missing Sample (p)'); ylabel('Mean Squared Error (MSE)');
legend(sig_names);