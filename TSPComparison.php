<?php

require_once 'tsp_genetic_algorithm.php';
require_once 'tsp_neural_network.php';

class TSPComparison {
    private $testCases;
    private $results;
    
    public function __construct() {
        $this->testCases = [];
        $this->results = [];
    }
    
    public function addTestCase($name, $cities) {
        $this->testCases[] = [
            'name' => $name,
            'cities' => $cities,
            'num_cities' => count($cities)
        ];
    }
    
    public function generateRandomTestCases($numCases = 3, $citySizes = [8, 10, 12]) {
        foreach ($citySizes as $i => $size) {
            $cities = $this->generateRandomCities($size, 100, 100, 1000 + $i);
            $this->addTestCase("Random_{$size}_cities", $cities);
        }
    }
    
    private function generateRandomCities($numCities, $maxX = 100, $maxY = 100, $seed = null) {
        if ($seed !== null) {
            srand($seed);
        }
        
        $cities = [];
        for ($i = 0; $i < $numCities; $i++) {
            $cities[] = [
                'x' => rand(0, $maxX),
                'y' => rand(0, $maxY),
                'name' => "City_" . $i
            ];
        }
        return $cities;
    }
    
    public function runComparison($runs = 3) {
        echo "=" . str_repeat("=", 80) . "\n";
        echo "TSP ALGORITHM COMPARISON FRAMEWORK\n";
        echo "=" . str_repeat("=", 80) . "\n\n";
        
        foreach ($this->testCases as $testCase) {
            echo "Testing: {$testCase['name']} ({$testCase['num_cities']} cities)\n";
            echo str_repeat("-", 60) . "\n";
            
            $gaResults = [];
            $nnResults = [];
            
            for ($run = 0; $run < $runs; $run++) {
                echo "Run " . ($run + 1) . "/{$runs}:\n";
                
                // Run Genetic Algorithm
                $startTime = microtime(true);
                $ga = new TSPGeneticAlgorithm(
                    $testCase['cities'], 
                    100,  // population size
                    200,  // generations
                    0.02, // mutation rate
                    0.1   // elitism rate
                );
                $gaResult = $ga->solve();
                $gaTime = microtime(true) - $startTime;
                
                $gaResults[] = [
                    'distance' => $gaResult['best_distance'],
                    'time' => $gaTime,
                    'generations' => count($gaResult['history']),
                    'final_avg_fitness' => end($gaResult['history'])['avg_fitness']
                ];
                
                echo "  GA: Distance = " . number_format($gaResult['best_distance'], 2) . 
                     ", Time = " . number_format($gaTime, 2) . "s\n";
                
                // Run Neural Network
                $startTime = microtime(true);
                $nn = new TSPNeuralNetwork(
                    $testCase['cities'],
                    500, // A parameter
                    500, // B parameter
                    200, // C parameter
                    500, // D parameter
                    400  // iterations
                );
                $nnResult = $nn->solve();
                $nnTime = microtime(true) - $startTime;
                
                $nnResults[] = [
                    'distance' => $nnResult['best_distance'],
                    'time' => $nnTime,
                    'iterations' => count($nnResult['energy_history']),
                    'final_energy' => end($nnResult['energy_history'])
                ];
                
                echo "  NN: Distance = " . number_format($nnResult['best_distance'], 2) . 
                     ", Time = " . number_format($nnTime, 2) . "s\n";
                echo "\n";
            }
            
            // Calculate statistics
            $gaStats = $this->calculateStats($gaResults);
            $nnStats = $this->calculateStats($nnResults);
            
            $this->results[] = [
                'test_case' => $testCase['name'],
                'num_cities' => $testCase['num_cities'],
                'ga_stats' => $gaStats,
                'nn_stats' => $nnStats,
                'runs' => $runs
            ];
            
            // Display summary for this test case
            $this->displayTestCaseSummary($testCase['name'], $gaStats, $nnStats);
            echo "\n";
        }
        
        // Display overall comparison
        $this->displayOverallComparison();
    }
    
    private function calculateStats($results) {
        $distances = array_column($results, 'distance');
        $times = array_column($results, 'time');
        
        return [
            'avg_distance' => array_sum($distances) / count($distances),
            'min_distance' => min($distances),
            'max_distance' => max($distances),
            'std_distance' => $this->calculateStdDev($distances),
            'avg_time' => array_sum($times) / count($times),
            'min_time' => min($times),
            'max_time' => max($times),
            'std_time' => $this->calculateStdDev($times)
        ];
    }
    
    private function calculateStdDev($values) {
        $mean = array_sum($values) / count($values);
        $variance = array_sum(array_map(function($x) use ($mean) {
            return pow($x - $mean, 2);
        }, $values)) / count($values);
        return sqrt($variance);
    }
    
    private function displayTestCaseSummary($testName, $gaStats, $nnStats) {
        echo "SUMMARY FOR {$testName}:\n";
        echo str_repeat("-", 40) . "\n";
        
        printf("%-20s %-15s %-15s\n", "Metric", "Genetic Alg.", "Neural Net.");
        printf("%-20s %-15s %-15s\n", str_repeat("-", 20), str_repeat("-", 15), str_repeat("-", 15));
        printf("%-20s %-15.2f %-15.2f\n", "Avg Distance:", $gaStats['avg_distance'], $nnStats['avg_distance']);
        printf("%-20s %-15.2f %-15.2f\n", "Best Distance:", $gaStats['min_distance'], $nnStats['min_distance']);
        printf("%-20s %-15.2f %-15.2f\n", "Worst Distance:", $gaStats['max_distance'], $nnStats['max_distance']);
        printf("%-20s %-15.2f %-15.2f\n", "Std Dev Distance:", $gaStats['std_distance'], $nnStats['std_distance']);
        printf("%-20s %-15.2f %-15.2f\n", "Avg Time (s):", $gaStats['avg_time'], $nnStats['avg_time']);
        printf("%-20s %-15.2f %-15.2f\n", "Best Time (s):", $gaStats['min_time'], $nnStats['min_time']);
        
        // Determine winner for this test case
        $winner = ($gaStats['avg_distance'] < $nnStats['avg_distance']) ? "Genetic Algorithm" : "Neural Network";
        $improvement = abs($gaStats['avg_distance'] - $nnStats['avg_distance']);
        $improvementPct = ($improvement / max($gaStats['avg_distance'], $nnStats['avg_distance'])) * 100;
        
        echo "\nWINNER: {$winner}\n";
        echo "Improvement: " . number_format($improvement, 2) . " units (" . number_format($improvementPct, 1) . "%)\n";
    }
    
    private function displayOverallComparison() {
        echo str_repeat("=", 80) . "\n";
        echo "OVERALL COMPARISON RESULTS\n";
        echo str_repeat("=", 80) . "\n\n";
        
        $gaWins = 0;
        $nnWins = 0;
        $totalGaDistance = 0;
        $totalNnDistance = 0;
        $totalGaTime = 0;
        $totalNnTime = 0;
        
        foreach ($this->results as $result) {
            if ($result['ga_stats']['avg_distance'] < $result['nn_stats']['avg_distance']) {
                $gaWins++;
            } else {
                $nnWins++;
            }
            
            $totalGaDistance += $result['ga_stats']['avg_distance'];
            $totalNnDistance += $result['nn_stats']['avg_distance'];
            $totalGaTime += $result['ga_stats']['avg_time'];
            $totalNnTime += $result['nn_stats']['avg_time'];
        }
        
        $numTests = count($this->results);
        $avgGaDistance = $totalGaDistance / $numTests;
        $avgNnDistance = $totalNnDistance / $numTests;
        $avgGaTime = $totalGaTime / $numTests;
        $avgNnTime = $totalNnTime / $numTests;
        
        echo "Test Cases Won:\n";
        echo "  Genetic Algorithm: {$gaWins}/{$numTests}\n";
        echo "  Neural Network: {$nnWins}/{$numTests}\n\n";
        
        echo "Average Performance Across All Tests:\n";
        printf("  %-20s: %10.2f\n", "GA Avg Distance", $avgGaDistance);
        printf("  %-20s: %10.2f\n", "NN Avg Distance", $avgNnDistance);
        printf("  %-20s: %10.2f seconds\n", "GA Avg Time", $avgGaTime);
        printf("  %-20s: %10.2f seconds\n", "NN Avg Time", $avgNnTime);
        
        echo "\nAlgorithm Analysis:\n";
        echo str_repeat("-", 40) . "\n";
        
        if ($gaWins > $nnWins) {
            $betterAlg = "Genetic Algorithm";
            $distanceAdvantage = (($avgNnDistance - $avgGaDistance) / $avgNnDistance) * 100;
        } else {
            $betterAlg = "Neural Network";  
            $distanceAdvantage = (($avgGaDistance - $avgNnDistance) / $avgGaDistance) * 100;
        }
        
        echo "Overall Winner: {$betterAlg}\n";
        echo "Average Distance Advantage: " . number_format($distanceAdvantage, 1) . "%\n";
        
        $timeAdvantage = (($avgGaTime - $avgNnTime) / max($avgGaTime, $avgNnTime)) * 100;
        if ($avgGaTime < $avgNnTime) {
            echo "Time Advantage: Genetic Algorithm is " . number_format(abs($timeAdvantage), 1) . "% faster\n";
        } else {
            echo "Time Advantage: Neural Network is " . number_format(abs($timeAdvantage), 1) . "% faster\n";
        }
        
        $this->generateRecommendations();
    }
    
    private function generateRecommendations() {
        echo "\nRECOMMENDATIONS:\n";
        echo str_repeat("-", 40) . "\n";
        
        $gaWins = 0;
        $nnWins = 0;
        $totalGaTime = 0;
        $totalNnTime = 0;
        
        foreach ($this->results as $result) {
            if ($result['ga_stats']['avg_distance'] < $result['nn_stats']['avg_distance']) {
                $gaWins++;
            } else {
                $nnWins++;
            }
            $totalGaTime += $result['ga_stats']['avg_time'];
            $totalNnTime += $result['nn_stats']['avg_time'];
        }
        
        $avgGaTime = $totalGaTime / count($this->results);
        $avgNnTime = $totalNnTime / count($this->results);
        
        echo "1. SOLUTION QUALITY:\n";
        if ($gaWins > $nnWins) {
            echo "   → Genetic Algorithm generally finds better solutions\n";
            echo "   → More consistent performance across different problem sizes\n";
        } else {
            echo "   → Neural Network shows competitive solution quality\n";
            echo "   → May work better for specific problem structures\n";
        }
        
        echo "\n2. COMPUTATIONAL EFFICIENCY:\n";
        if ($avgGaTime < $avgNnTime) {
            echo "   → Genetic Algorithm is more time-efficient\n";
        } else {
            echo "   → Neural Network completes faster on average\n";
        }
        
        echo "\n3. USE CASE RECOMMENDATIONS:\n";
        echo "   → Genetic Algorithm: Best for general TSP problems, good balance of quality and speed\n";
        echo "   → Neural Network: Interesting for research, parallel implementation potential\n";
        echo "   → For production systems: Consider genetic algorithm for reliability\n";
        echo "   → For larger instances: Both may need parameter tuning\n";
        
        echo "\n4. IMPROVEMENT OPPORTUNITIES:\n";
        echo "   → GA: Try different crossover operators, adaptive parameters\n";
        echo "   → NN: Experiment with different energy function weights\n";
        echo "   → Both: Implement local search improvements (2-opt, 3-opt)\n";
        echo "   → Consider hybrid approaches combining both methods\n";
    }
    
    public function exportResults($filename = 'tsp_comparison_results.json') {
        $exportData = [
            'timestamp' => date('Y-m-d H:i:s'),
            'test_cases' => array_map(function($tc) {
                return [
                    'name' => $tc['name'],
                    'num_cities' => $tc['num_cities']
                ];
            }, $this->testCases),
            'results' => $this->results,
            'summary' => [
                'total_tests' => count($this->results),
                'ga_wins' => array_sum(array_map(function($r) {
                    return $r['ga_stats']['avg_distance'] < $r['nn_stats']['avg_distance'] ? 1 : 0;
                }, $this->results)),
                'nn_wins' => array_sum(array_map(function($r) {
                    return $r['ga_stats']['avg_distance'] >= $r['nn_stats']['avg_distance'] ? 1 : 0;
                }, $this->results))
            ]
        ];
        
        file_put_contents($filename, json_encode($exportData, JSON_PRETTY_PRINT));
        echo "Results exported to: {$filename}\n";
    }
}

// Main execution
echo "TSP Algorithm Comparison - Portfolio Project\n";
echo "Comparing Genetic Algorithm vs Neural Network (Hopfield)\n\n";

// Create comparison instance
$comparison = new TSPComparison();

// Generate test cases
$comparison->generateRandomTestCases(3, [6, 8, 10]);

// Add a specific challenging test case
$challengingCities = [
    ['x' => 10, 'y' => 10, 'name' => 'A'],
    ['x' => 90, 'y' => 10, 'name' => 'B'], 
    ['x' => 90, 'y' => 90, 'name' => 'C'],
    ['x' => 10, 'y' => 90, 'name' => 'D'],
    ['x' => 50, 'y' => 50, 'name' => 'E'],
    ['x' => 30, 'y' => 70, 'name' => 'F'],
    ['x' => 70, 'y' => 30, 'name' => 'G']
];
$comparison->addTestCase("Structured_7_cities", $challengingCities);

// Run comparison with multiple runs for statistical significance
$comparison->runComparison(3);

// Export results for further analysis
$comparison->exportResults();

echo "\n" . str_repeat("=", 80) . "\n";
echo "PORTFOLIO DEMONSTRATION COMPLETE\n";
echo str_repeat("=", 80) . "\n";
echo "This comparison demonstrates:\n";
echo "• Implementation of two different optimization approaches\n";
echo "• Statistical analysis and performance comparison\n";
echo "• Real-world problem-solving with multiple algorithms\n";
echo "• Comprehensive testing and evaluation methodology\n";
echo "• Professional code structure and documentation\n";

?>
