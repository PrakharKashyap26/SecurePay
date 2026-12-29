package com.securepay.fraud;

public interface FraudScoringClient {
    FraudScoringDtos.ScoreResponse score(FraudScoringDtos.ScoreRequest request);
}
