# Formula 1 Grid Position and Race Performance

This Foundations of Data Science project asks whether starting closer to the front of the Formula 1 grid improves a driver's chances of finishing in a higher performance category after accounting for the team's recent results.

## Data and approach

The project uses historical race results from [F1DB](https://github.com/f1db/f1db). Each observation represents one driver in one Grand Prix and includes their starting grid position, finishing position grouped into six ordered categories, and the constructor's total points from the five previous Grands Prix.

The planned analysis compares two Bayesian ordered logistic models. One uses starting grid position alone, and the other also includes recent constructor points to account for team competitiveness.
