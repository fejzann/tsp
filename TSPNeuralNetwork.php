<?php

class TSPNeuralNetwork {
    private $cities;
    private $distances;
    private $numCities;
    private $neurons;
    private $weights;
    private $A, $B, $C, $D; // Energy function parameters
    private $iterations;
    private $temperature;
    private $coolingRate;
    private $bestSolution;
    private $bestDistance;
    private $energyHistory;
    
    public function __construct($cities, $A = 500, $B = 500, $C = 200, $D = 500, $iterations = 1000) {
        $this->cities = $cities;
        $this->numCities = count($cities);
        $this->A = $A; // Constraint: each city visited once
        $this->B = $B; // Constraint: each position filled once  
        $this->C = $C; // Distance minimization
        $this->D = $D; // Valid tour constraint
        $this->iterations = $iterations;
        $this->temperature = 1.0;
        $this->coolingRate = 0.99;
        $this->energyHistory = [];
        
        $this->calculateDistances();
        $this->initializeNeurons();
        $this->calculateWeights();
    }
    
    private function calculateDistances() {
        $n = $this->numCities;
        $this->distances = array_fill(0, $n, array_fill(0, $n, 0));
        
        for ($i = 0; $i < $n; $i++) {
            for ($j = 0; $j < $n; $j++) {
                if ($i != $j) {
                    $dx = $this->cities[$i]['x'] - $this->cities[$j]['x'];
                    $dy = $this->cities[$i]['y'] - $this->cities[$j]['y'];
                    $this->distances[$i][$j] = sqrt($dx * $dx + $dy * $dy);
                }
            }
        }
    }
    
    private function initializeNeurons() {
        // Initialize N x N matrix of neurons (city x position)
        // V[i][j] represents whether city i is in position j of the tour
        $this->neurons = [];
        
        for ($i = 0; $i < $this->numCities; $i++) {
            for ($j = 0; $j < $this->numCities; $j++) {
                // Add small random noise around 1/N
                $this->neurons[$i][$j] = (1.0 / $this->numCities) + (rand() - 0.5) * 0.1 / $this->numCities;
            }
        }
    }
    
    private function calculateWeights() {
        // Calculate connection weights based on Hopfield TSP formulation
        $this->weights = [];
        $n = $this->numCities;
        
        for ($i = 0; $i < $n; $i++) {
            for ($j = 0; $j < $n; $j++) {
                $this->weights[$i][$j] = [];
                
                for ($k = 0; $k < $n; $k++) {
                    $this->weights[$i][$j][$k] = [];
                    
                    for ($l = 0; $l < $n; $l++) {
                        $weight = 0;
                        
                        // Constraint A: each city appears exactly once
                        if ($i == $k && $j != $l) {
                            $weight -= $this->A;
                        }
                        
                        // Constraint B: each position has exactly one city
                        if ($i != $k && $j == $l) {
                            $weight -= $this->B;
                        }
                        
                        // Constraint C: minimize tour length
                        if ($j == ($l + 1) % $n || $j == ($l - 1 + $n) % $n) {
                            $weight -= $this->C * $this->distances[$i][$k];
                        }
                        
                        // Constraint D: ensure valid tour (global inhibition)
                        if ($i != $k && $j != $l) {
                            $weight -= $this->D / ($n * $n);
                        }
                        
                        $this->weights[$i][$j][$k][$l] = $weight;
                    }
                }
            }
        }
    }
    
    private function calculateEnergy() {
        $energy = 0;
        $n = $this->numCities;
        
        // Term A: Each city appears exactly once
        for ($i = 0; $i < $n; $i++) {
            $sum = 0;
            for ($j = 0; $j < $n; $j++) {
                $sum += $this->neurons[$i][$j];
            }
            $energy += $this->A * pow($sum - 1, 2);
        }
        
        // Term B: Each position has exactly one city
        for ($j = 0; $j < $n; $j++) {
            $sum = 0;
            for ($i = 0; $i < $n; $i++) {
                $sum += $this->neurons[$i][$j];
            }
            $energy += $this->B * pow($sum - 1, 2);
        }
        
        // Term C: Minimize tour length
        for ($i = 0; $i < $n; $i++) {
            for ($j = 0; $j < $n; $j++) {
                for ($k = 0; $k < $n; $k++) {
                    $nextJ = ($j + 1) % $n;
                    $energy += $this->C * $this->distances[$i][$k] * 
                              $this->neurons[$i][$j] * $this->neurons[$k][$nextJ];
                }
            }
        }
        
        // Term D: Global inhibition
        $totalActivation = 0;
        for ($i = 0; $i < $n; $i++) {
            for ($j = 0; $j < $n; $j++) {
                $totalActivation += $this->neurons[$i][$j];
            }
        }
        $energy += $this->D * pow($totalActivation - $n, 2);
        
        return $energy;
    }
    
    private function sigmoid($x, $temperature = 1.0) {
        return 1.0 / (1.0 + exp(-$x / $temperature));
    }
    
    private function updateNeurons() {
        $newNeurons = $this->neurons;
        $n = $this->numCities;
        
        for ($i = 0; $i < $n; $i++) {
            for ($j = 0; $j < $n; $j++) {
                $input = 0;
                
                // Calculate total input to neuron (i,j)
                for ($k = 0; $k < $n; $k++) {
                    for ($l = 0; $l < $n; $l++) {
                        if (!($i == $k && $j == $l)) {
                            $input += $this->weights[$i][$j][$k][$l] * $this->neurons[$k][$l];
                        }
                    }
                }
                
                // Update neuron activation using sigmoid
                $newNeurons[$i][$j] = $this->sigmoid($input, $this->temperature);
            }
        }
        
        $this->neurons = $newNeurons;
    }
    
    private function extractTour() {
        $tour = [];
        $n = $this->numCities;
        
        // Find the most active neuron for each position
        for ($j = 0; $j < $n; $j++) {
            $maxActivation = -1;
            $selectedCity = -1;
            
            for ($i = 0; $i < $n; $i++) {
                if ($this->neurons[$i][$j] > $maxActivation) {
                    $maxActivation = $this->neurons[$i][$j];
                    $selectedCity = $i;
                }
            }
            
            if ($selectedCity != -1) {
                $tour[] = $selectedCity;
            }
        }
        
        // Clean up tour (remove duplicates, add missing cities)
        $tour = array_unique($tour);
        $allCities = range(0, $n - 1);
        $missingCities = array_diff($allCities, $tour);
        
        // Add missing cities
        foreach ($missingCities as $city) {
            $tour[] = $city;
        }
        
        // Ensure we have exactly n cities
        $tour = array_slice($tour, 0, $n);
        
        return array_values($tour);
    }
    
    private function calculateTourDistance($tour) {
        $totalDistance = 0;
        $n = count($tour);
        
        for ($i = 0; $i < $n; $i++) {
            $from = $tour[$i];
            $to = $tour[($i + 1) % $n];
            $totalDistance += $this->distances[$from][$to];
        }
        
        return $totalDistance;
    }
    
    private function improveTour($tour) {
        // Apply 2-opt improvement
        $n = count($tour);
        $improved = true;
        $bestTour = $tour;
        $bestDistance = $this->calculateTourDistance($tour);
        
        while ($improved) {
            $improved = false;
            
            for ($i = 1; $i < $n - 2; $i++) {
                for ($j = $i + 1; $j < $n; $j++) {
                    if ($j - $i == 1) continue;
                    
                    // Create new tour by reversing segment between i and j
                    $newTour = array_merge(
                        array_slice($bestTour, 0, $i),
                        array_reverse(array_slice($bestTour, $i, $j - $i + 1)),
                        array_slice($bestTour, $j + 1)
                    );
                    
                    $newDistance = $this->calculateTourDistance($newTour);
                    
                    if ($newDistance < $bestDistance) {
                        $bestTour = $newTour;
                        $bestDistance = $newDistance;
                        $improved = true;
                    }
                }
            }
        }
        
        return [$bestTour, $bestDistance];
    }
    
    public function solve() {
        echo "Starting TSP Neural Network (Hopfield Network)...\n";
        echo "Cities: " . $this->numCities . "\n";
        echo "Iterations: " . $this->iterations . "\n\n";
        
        $this->bestDistance = PHP_FLOAT_MAX;
        
        for ($iteration = 0; $iteration < $this->iterations; $iteration++) {
            // Update neurons
            $this->updateNeurons();
            
            // Calculate energy
            $energy = $this->calculateEnergy();
            $this->energyHistory[] = $energy;
            
            // Extract current tour
            $currentTour = $this->extractTour();
            $currentDistance = $this->calculateTourDistance($currentTour);
            
            // Apply local improvement
            if ($iteration % 50 == 0) {
                list($improvedTour, $improvedDistance) = $this->improveTour($currentTour);
                $currentTour = $improvedTour;
                $currentDistance = $improvedDistance;
            }
            
            // Update best solution
            if ($currentDistance < $this->bestDistance) {
                $this->bestSolution = $currentTour;
                $this->bestDistance = $currentDistance;
            }
            
            // Cool down temperature
            $this->temperature *= $this->coolingRate;
            
            // Progress report
            if ($iteration % 100 == 0 || $iteration == $this->iterations - 1) {
                echo "Iteration {$iteration}: Energy = " . number_format($energy, 2) . 
                     ", Best Distance = " . number_format($this->bestDistance, 2) . 
                     ", Temperature = " . number_format($this->temperature, 4) . "\n";
            }
        }
        
        return [
            'best_route' => $this->bestSolution,
            'best_distance' => $this->bestDistance,
            'energy_history' => $this->energyHistory
        ];
    }
    
    public function getBestSolution() {
        return [
            'route' => $this->bestSolution,
            'distance' => $this->bestDistance,
            'cities' => array_map(function($index) {
                return $this->cities[$index];
            }, $this->bestSolution)
        ];
    }
    
    public function visualizeRoute($route = null) {
        if ($route === null) {
            $route = $this->bestSolution;
        }
        
        echo "\nNeural Network Route visualization:\n";
        for ($i = 0; $i < count($route); $i++) {
            $cityIndex = $route[$i];
            $city = $this->cities[$cityIndex];
            echo "City {$cityIndex}: ({$city['x']}, {$city['y']})";
            if ($i < count($route) - 1) {
                echo " -> ";
            } else {
                echo " -> City {$route[0]} (return to start)";
            }
            echo "\n";
        }
        echo "\nTotal Distance: " . number_format($this->calculateTourDistance($route), 2) . "\n";
    }
    
    public function getNeuronActivations() {
        return $this->neurons;
    }
    
    public function visualizeNeuronMatrix() {
        echo "\nNeuron Activation Matrix (City x Position):\n";
        echo "     ";
        for ($j = 0; $j < $this->numCities; $j++) {
            echo sprintf("Pos%2d ", $j);
        }
        echo "\n";
        
        for ($i = 0; $i < $this->numCities; $i++) {
            echo sprintf("C%2d: ", $i);
            for ($j = 0; $j < $this->numCities; $j++) {
                echo sprintf("%5.2f ", $this->neurons[$i][$j]);
            }
            echo "\n";
        }
    }
}

// Test with the same cities as genetic algorithm for comparison
function generateRandomCities($numCities, $maxX = 100, $maxY = 100, $seed = null) {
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

// Use same seed for reproducible comparison
$cities = generateRandomCities(8, 100, 100, 12345);

echo "Generated Cities for Neural Network:\n";
foreach ($cities as $i => $city) {
    echo "City {$i}: ({$city['x']}, {$city['y']})\n";
}
echo "\n";

// Run neural network
$nn = new TSPNeuralNetwork($cities, 500, 500, 200, 500, 800);
$result = $nn->solve();

echo "\n" . str_repeat("=", 50) . "\n";
echo "NEURAL NETWORK RESULTS\n";
echo str_repeat("=", 50) . "\n";

$nn->visualizeRoute();

// Show neuron matrix
$nn->visualizeNeuronMatrix();

// Performance metrics
echo "\nPerformance Metrics:\n";
echo "Final Best Distance: " . number_format($result['best_distance'], 2) . "\n";
echo "Iterations: " . count($result['energy_history']) . "\n";
echo "Final Energy: " . number_format(end($result['energy_history']), 2) . "\n";

// Energy improvement
$initialEnergy = $result['energy_history'][0];
$finalEnergy = end($result['energy_history']);
$energyReduction = (($initialEnergy - $finalEnergy) / $initialEnergy) * 100;
echo "Energy Reduction: " . number_format($energyReduction, 2) . "%\n";

?>
