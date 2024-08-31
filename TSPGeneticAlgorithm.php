<?php

class TSPGeneticAlgorithm {
    private $cities;
    private $distances;
    private $populationSize;
    private $generations;
    private $mutationRate;
    private $elitismRate;
    private $population;
    private $bestSolution;
    private $bestDistance;
    private $generationHistory;
    
    public function __construct($cities, $populationSize = 100, $generations = 500, $mutationRate = 0.02, $elitismRate = 0.1) {
        $this->cities = $cities;
        $this->populationSize = $populationSize;
        $this->generations = $generations;
        $this->mutationRate = $mutationRate;
        $this->elitismRate = $elitismRate;
        $this->calculateDistances();
        $this->generationHistory = [];
    }
    
    private function calculateDistances() {
        $n = count($this->cities);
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
    
    private function calculateFitness($route) {
        $totalDistance = 0;
        $n = count($route);
        
        for ($i = 0; $i < $n; $i++) {
            $from = $route[$i];
            $to = $route[($i + 1) % $n];
            $totalDistance += $this->distances[$from][$to];
        }
        
        return 1 / (1 + $totalDistance); // Higher fitness for shorter routes
    }
    
    private function calculateDistance($route) {
        $totalDistance = 0;
        $n = count($route);
        
        for ($i = 0; $i < $n; $i++) {
            $from = $route[$i];
            $to = $route[($i + 1) % $n];
            $totalDistance += $this->distances[$from][$to];
        }
        
        return $totalDistance;
    }
    
    private function initializePopulation() {
        $this->population = [];
        $cityIndices = range(0, count($this->cities) - 1);
        
        for ($i = 0; $i < $this->populationSize; $i++) {
            $route = $cityIndices;
            shuffle($route);
            $this->population[] = [
                'route' => $route,
                'fitness' => $this->calculateFitness($route)
            ];
        }
        
        // Sort by fitness (descending)
        usort($this->population, function($a, $b) {
            return $b['fitness'] <=> $a['fitness'];
        });
        
        $this->bestSolution = $this->population[0]['route'];
        $this->bestDistance = $this->calculateDistance($this->bestSolution);
    }
    
    private function selection() {
        // Tournament selection
        $tournamentSize = 5;
        $selected = [];
        
        for ($i = 0; $i < $this->populationSize; $i++) {
            $tournament = [];
            for ($j = 0; $j < $tournamentSize; $j++) {
                $tournament[] = $this->population[rand(0, count($this->population) - 1)];
            }
            
            usort($tournament, function($a, $b) {
                return $b['fitness'] <=> $a['fitness'];
            });
            
            $selected[] = $tournament[0];
        }
        
        return $selected;
    }
    
    private function crossover($parent1, $parent2) {
        $n = count($parent1['route']);
        $start = rand(0, $n - 2);
        $end = rand($start + 1, $n - 1);
        
        // Order crossover (OX)
        $offspring = array_fill(0, $n, -1);
        
        // Copy segment from parent1
        for ($i = $start; $i <= $end; $i++) {
            $offspring[$i] = $parent1['route'][$i];
        }
        
        // Fill remaining positions from parent2
        $parent2Cities = array_values(array_diff($parent2['route'], array_slice($parent1['route'], $start, $end - $start + 1)));
        $j = 0;
        
        for ($i = 0; $i < $n; $i++) {
            if ($offspring[$i] === -1) {
                $offspring[$i] = $parent2Cities[$j++];
            }
        }
        
        return [
            'route' => $offspring,
            'fitness' => $this->calculateFitness($offspring)
        ];
    }
    
    private function mutate($individual) {
        if (rand(0, 100) / 100 < $this->mutationRate) {
            $route = $individual['route'];
            $n = count($route);
            
            // Swap mutation
            $i = rand(0, $n - 1);
            $j = rand(0, $n - 1);
            
            $temp = $route[$i];
            $route[$i] = $route[$j];
            $route[$j] = $temp;
            
            return [
                'route' => $route,
                'fitness' => $this->calculateFitness($route)
            ];
        }
        
        return $individual;
    }
    
    public function solve() {
        echo "Starting TSP Genetic Algorithm...\n";
        echo "Cities: " . count($this->cities) . "\n";
        echo "Population Size: " . $this->populationSize . "\n";
        echo "Generations: " . $this->generations . "\n\n";
        
        $this->initializePopulation();
        
        for ($generation = 0; $generation < $this->generations; $generation++) {
            // Selection
            $selected = $this->selection();
            
            // Create new population
            $newPopulation = [];
            
            // Elitism - keep best individuals
            $eliteCount = (int)($this->populationSize * $this->elitismRate);
            for ($i = 0; $i < $eliteCount; $i++) {
                $newPopulation[] = $this->population[$i];
            }
            
            // Generate offspring
            while (count($newPopulation) < $this->populationSize) {
                $parent1 = $selected[rand(0, count($selected) - 1)];
                $parent2 = $selected[rand(0, count($selected) - 1)];
                
                $offspring = $this->crossover($parent1, $parent2);
                $offspring = $this->mutate($offspring);
                
                $newPopulation[] = $offspring;
            }
            
            $this->population = $newPopulation;
            
            // Sort by fitness
            usort($this->population, function($a, $b) {
                return $b['fitness'] <=> $a['fitness'];
            });
            
            // Update best solution
            $currentBest = $this->calculateDistance($this->population[0]['route']);
            if ($currentBest < $this->bestDistance) {
                $this->bestSolution = $this->population[0]['route'];
                $this->bestDistance = $currentBest;
            }
            
            // Store generation data
            $this->generationHistory[] = [
                'generation' => $generation,
                'best_distance' => $this->bestDistance,
                'avg_fitness' => array_sum(array_column($this->population, 'fitness')) / count($this->population)
            ];
            
            // Progress report
            if ($generation % 50 == 0 || $generation == $this->generations - 1) {
                echo "Generation {$generation}: Best Distance = " . number_format($this->bestDistance, 2) . "\n";
            }
        }
        
        return [
            'best_route' => $this->bestSolution,
            'best_distance' => $this->bestDistance,
            'history' => $this->generationHistory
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
        
        echo "\nRoute visualization:\n";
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
        echo "\nTotal Distance: " . number_format($this->calculateDistance($route), 2) . "\n";
    }
}

// Example usage and testing
function generateRandonCitiesGA($numCities, $maxX = 100, $maxY = 100) {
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

// Test with sample cities
$cities = generateRandonCitiesGA(10);

echo "Generated Cities:\n";
foreach ($cities as $i => $city) {
    echo "City {$i}: ({$city['x']}, {$city['y']})\n";
}
echo "\n";

// Run genetic algorithm
$ga = new TSPGeneticAlgorithm($cities, 100, 300, 0.02, 0.1);
$result = $ga->solve();

echo "\n" . str_repeat("=", 50) . "\n";
echo "GENETIC ALGORITHM RESULTS\n";
echo str_repeat("=", 50) . "\n";

$ga->visualizeRoute();

// Performance metrics
$finalGeneration = end($result['history']);
echo "\nPerformance Metrics:\n";
echo "Final Best Distance: " . number_format($result['best_distance'], 2) . "\n";
echo "Generations: " . count($result['history']) . "\n";
echo "Final Average Fitness: " . number_format($finalGeneration['avg_fitness'], 6) . "\n";

// Show improvement over time
$firstGeneration = $result['history'][0];
$improvement = (($firstGeneration['best_distance'] - $result['best_distance']) / $firstGeneration['best_distance']) * 100;
echo "Improvement: " . number_format($improvement, 2) . "%\n";

?>
