package com.securepay.demo;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.TestExecutionListeners;
import org.springframework.test.context.support.DependencyInjectionTestExecutionListener;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import static org.junit.jupiter.api.Assertions.*;
import com.securepay.payment.EmailOtpRepository;
import com.securepay.payment.EmailOtp;
import org.springframework.beans.factory.annotation.Autowired;
import java.math.BigDecimal;
import java.time.Instant;
@TestExecutionListeners(DependencyInjectionTestExecutionListener.class)
@ActiveProfiles("test")
@SpringBootTest(webEnvironment=SpringBootTest.WebEnvironment.RANDOM_PORT,
    properties={"spring.datasource.url=jdbc:h2:mem:securepay_http;MODE=PostgreSQL;DB_CLOSE_DELAY=-1",
        "spring.datasource.driver-class-name=org.h2.Driver","spring.datasource.username=sa","spring.datasource.password="})
class WalletHttpIntegrationTest {
    @org.springframework.boot.test.context.TestConfiguration
    static class StubFraudConfig {
        @org.springframework.context.annotation.Bean
        @org.springframework.context.annotation.Primary
        com.securepay.fraud.FraudScoringClient stubFraudClient() {
            return req -> new com.securepay.fraud.FraudScoringDtos.ScoreResponse(
                    req.request_id(), req.fixture_mode() ? req.demo_scenario_percent() / 100.0 : 0.02,
                    req.fixture_mode() ? (req.demo_scenario_percent() < 40 ? "LOW" : req.demo_scenario_percent() < 60 ? "MEDIUM" : req.demo_scenario_percent() < 80 ? "HIGH" : "CRITICAL") : "LOW",
                    req.fixture_mode() ? (req.demo_scenario_percent() < 40 ? "APPROVE" : req.demo_scenario_percent() < 60 ? "STEP_UP" : req.demo_scenario_percent() < 80 ? "HOLD" : "REJECT") : "APPROVE",
                    java.util.List.of(new com.securepay.fraud.FraudScoringDtos.ReasonCode("NORMAL_PATTERN", "Test stub approve.")),
                    "test-stub", 0.5, req.fixture_mode(), req.demo_scenario_percent()
            );
        }
    }
    @Value("${local.server.port}") int port;
    @Autowired EmailOtpRepository otpRepository;
    @Autowired DemoUserRoleRepository demoRoles;
    private final HttpClient client=HttpClient.newHttpClient();
    private HttpResponse<String> request(String path,String body) throws Exception {
        var builder=HttpRequest.newBuilder(URI.create("http://127.0.0.1:"+port+path));
        if(body!=null) builder.header("Content-Type","application/json").POST(HttpRequest.BodyPublishers.ofString(body));
        else builder.GET();
        return client.send(builder.build(),HttpResponse.BodyHandlers.ofString());
    }
    private HttpResponse<String> post(String path,String body) throws Exception {
        var req=HttpRequest.newBuilder(URI.create("http://127.0.0.1:"+port+path)).header("Content-Type","application/json")
            .POST(HttpRequest.BodyPublishers.ofString(body)).build();
        return client.send(req,HttpResponse.BodyHandlers.ofString());
    }
    private String paymentId(String body) {
        var m=java.util.regex.Pattern.compile("\\\"id\\\":\\\"([^\\\"]+)\\\"").matcher(body);
        assertTrue(m.find(),body); return m.group(1);
    }
    private BigDecimal walletBalance() throws Exception {
        var m=java.util.regex.Pattern.compile("\\\"reference\\\":\\\"SP100284\\\",\\\"name\\\":\\\"[^\\\"]+\\\",\\\"balance\\\":([0-9.]+)").matcher(request("/api/demo/accounts",null).body());
        assertTrue(m.find()); return new BigDecimal(m.group(1));
    }
    @Test void servesDashboardAndRecordsPayment() throws Exception {
        var home=request("/",null);
        assertEquals(200,home.statusCode());
        assertTrue(home.body().contains("SecurePay"));
        var accounts=request("/api/demo/accounts",null);
        assertEquals(200,accounts.statusCode());
        assertTrue(accounts.body().contains("SP100284"));
        assertTrue(accounts.body().contains("SP100619"));
        assertTrue(accounts.body().contains("SP100843"));
        assertTrue(accounts.body().contains("SP300001"));
        assertEquals("REVIEWER_ADMIN", demoRoles.findById("admin").orElseThrow().role);
        assertTrue(request("/api/admin/fraud-cases",null).statusCode()==403,"admin API must fail closed without a key");
        assertTrue(request("/api/demo/payments",null).body().contains("HIST-SP100284-1"),"demo history is seeded");
        var payment=request("/api/demo/payments","{\"accountReference\":\"SP100284\",\"beneficiaryReference\":\"SP200381\",\"amount\":\"42.50\"}");
        assertEquals(200,payment.statusCode(),payment.body());
        var history=request("/api/demo/payments",null);
        assertEquals(200,history.statusCode());
        assertTrue(history.body().contains("42.50"));
        var matcher=java.util.regex.Pattern.compile("\"id\":\"([^\"]+)\"").matcher(payment.body());
        assertTrue(matcher.find());
        var receipt=request("/api/demo/payments/"+matcher.group(1),null);
        assertEquals(200,receipt.statusCode(),receipt.body());
        assertTrue(receipt.body().contains("42.50"));
        var notice=request("/api/demo/notifications",null);
        assertEquals(200,notice.statusCode());
        assertTrue(notice.body().contains("Rohan Mehta"));
    }
    @Test void createsAccountsAndBeneficiaries() throws Exception {
        var account=request("/api/demo/accounts","{\"name\":\"Travel savings\"}");
        assertEquals(200,account.statusCode(),account.body());
        assertTrue(account.body().contains("Travel savings"));
        var beneficiary=request("/api/demo/beneficiaries","{\"name\":\"Demo recipient\",\"reference\":\"SP200999\"}");
        assertEquals(200,beneficiary.statusCode(),beneficiary.body());
        var duplicate=request("/api/demo/beneficiaries","{\"name\":\"Demo recipient\",\"reference\":\"SP200999\"}");
        assertEquals(400,duplicate.statusCode());
    }

    @Test void otpMustVerifyBeforeDebitAndIsSingleUse() throws Exception {
        BigDecimal before=walletBalance();
        var created=post("/api/demo/payments", "{\"accountReference\":\"SP100284\",\"beneficiaryReference\":\"SP200381\",\"amount\":\"25.00\",\"fixtureMode\":true,\"demoScenarioPercent\":65}");
        assertEquals(200,created.statusCode(),created.body());
        assertTrue(created.body().contains("OTP_REQUIRED"));
        String id=paymentId(created.body());
        assertEquals(0,before.compareTo(walletBalance()),"pending OTP must not debit");
        var outbox=request("/api/demo/dev-outbox/"+id,null);
        String code=outbox.body().replaceAll(".*\\\"code\\\":\\\"([0-9]{6})\\\".*","$1");
        assertEquals(6,code.length());
        var cooldown=post("/api/demo/payments/"+id+"/otp/resend","{}");
        assertEquals(400,cooldown.statusCode());
        assertEquals(200,post("/api/demo/payments/"+id+"/otp/verify","{\"code\":\""+code+"\"}").statusCode());
        assertEquals(0,before.subtract(new BigDecimal("25.00")).compareTo(walletBalance()));
        assertEquals(400,post("/api/demo/payments/"+id+"/otp/verify","{\"code\":\""+code+"\"}").statusCode());
        assertEquals(0,before.subtract(new BigDecimal("25.00")).compareTo(walletBalance()),"replay must not debit twice");
    }

    @Test void otpLockoutAndExpiryDoNotDebit() throws Exception {
        BigDecimal before=walletBalance();
        var created=post("/api/demo/payments", "{\"accountReference\":\"SP100284\",\"beneficiaryReference\":\"SP200381\",\"amount\":\"10.00\",\"fixtureMode\":true,\"demoScenarioPercent\":75}");
        String id=paymentId(created.body());
        String code=request("/api/demo/dev-outbox/"+id,null).body().replaceAll(".*\\\"code\\\":\\\"([0-9]{6})\\\".*","$1");
        String wrong=String.format("%06d",(Integer.parseInt(code)+1)%1_000_000);
        for(int i=0;i<5;i++) assertEquals(400,post("/api/demo/payments/"+id+"/otp/verify","{\"code\":\""+wrong+"\"}").statusCode());
        assertTrue(request("/api/demo/payments/"+id+"/otp",null).body().contains("\"remainingAttempts\":0"));
        assertEquals(0,before.compareTo(walletBalance()),"locked OTP must not debit");
        var second=post("/api/demo/payments", "{\"accountReference\":\"SP100284\",\"beneficiaryReference\":\"SP200381\",\"amount\":\"10.00\",\"fixtureMode\":true,\"demoScenarioPercent\":65}");
        String secondId=paymentId(second.body());
        EmailOtp otp=otpRepository.findByPaymentId(secondId).orElseThrow();
        otp.expiresAt=Instant.now().minusSeconds(1); otpRepository.saveAndFlush(otp);
        assertEquals(400,post("/api/demo/payments/"+secondId+"/otp/verify","{\"code\":\"000000\"}").statusCode());
        assertEquals(0,before.compareTo(walletBalance()),"expired OTP must not debit");
    }

    @Test void confirmationAndRejectionBandsNeverSettleBeforeRequiredAction() throws Exception {
        BigDecimal before=walletBalance();
        var confirm=post("/api/demo/payments", "{\"accountReference\":\"SP100284\",\"beneficiaryReference\":\"SP200381\",\"amount\":\"12.00\",\"fixtureMode\":true,\"demoScenarioPercent\":55}");
        String confirmId=paymentId(confirm.body()); assertTrue(confirm.body().contains("CONFIRMATION_REQUIRED"));
        assertEquals(0,before.compareTo(walletBalance()));
        assertEquals(200,post("/api/demo/payments/"+confirmId+"/confirm","{}").statusCode());
        assertEquals(0,before.subtract(new BigDecimal("12.00")).compareTo(walletBalance()));
        BigDecimal afterConfirm=walletBalance();
        var rejected=post("/api/demo/payments", "{\"accountReference\":\"SP100284\",\"beneficiaryReference\":\"SP200381\",\"amount\":\"12.00\",\"fixtureMode\":true,\"demoScenarioPercent\":85}");
        assertTrue(rejected.body().contains("REJECTED")); assertEquals(0,afterConfirm.compareTo(walletBalance()));
    }


    @Test void declinedPaymentLeavesWalletUnchanged() throws Exception {
        var before=request("/api/demo/accounts",null).body();
        var ledger=request("/api/demo/payments",null).body();
        var notices=request("/api/demo/notifications",null).body();
        var response=request("/api/demo/payments",
            "{\"accountReference\":\"SP100284\",\"beneficiaryReference\":\"SP200381\",\"amount\":\"999999\"}");
        assertEquals(400,response.statusCode());
        assertTrue(response.body().contains("Insufficient funds"));
        assertEquals(before,request("/api/demo/accounts",null).body());
        assertEquals(ledger,request("/api/demo/payments",null).body());
        assertEquals(notices,request("/api/demo/notifications",null).body());
    }
}
